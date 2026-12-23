module Impact

using ..Nthwise:
    _sym,
    _check,
    _to_rm2_f64,
    _to_rm2_i64,
    _to_rm3_f64,
    _from_rm2,
    _from_rm3,
    _idx0_opt,
    _extract_impact_result,
    _extract_partitioned_impact_result,
    _pack_conditionals_4d,
    FlowConfig,
    TrainConfig

function fit_decay_curve(lags::AbstractVector{<:Real}, values::AbstractVector{<:Real}; model::AbstractString = "double_exp", horizon::AbstractString = "infinite")
    l = Float64.(collect(lags))
    v = Float64.(collect(values))
    length(l) == length(v) || throw(ArgumentError("lags and values must have equal length"))
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    _check(ccall(_sym(:nthwise_impact_fit_decay_curve), Int32, (Ptr{Float64}, Ptr{Float64}, Csize_t, Cstring, Cstring, Ref{Ptr{Cvoid}}), l, v, Csize_t(length(l)), String(model), String(horizon), ref))
    ptr = ref[]
    try
        imp = ccall(_sym(:nthwise_decay_fit_impact), Float64, (Ptr{Cvoid},), ptr)
        asym = ccall(_sym(:nthwise_decay_fit_asymptotic), Float64, (Ptr{Cvoid},), ptr)
        mse = ccall(_sym(:nthwise_decay_fit_mse), Float64, (Ptr{Cvoid},), ptr)
        np = Int(ccall(_sym(:nthwise_decay_fit_n_params), Csize_t, (Ptr{Cvoid},), ptr))
        nl = Int(ccall(_sym(:nthwise_decay_fit_n_lags), Csize_t, (Ptr{Cvoid},), ptr))
        params = Vector{Float64}(undef, np)
        fitted = Vector{Float64}(undef, nl)
        _check(ccall(_sym(:nthwise_decay_fit_copy), Int32, (Ptr{Cvoid}, Ptr{Float64}, Ptr{Float64}), ptr, params, fitted))
        return (impact = imp, asymptotic = asym, params = params, fitted = fitted, mse = mse)
    finally
        ccall(_sym(:nthwise_decay_fit_free), Cvoid, (Ptr{Cvoid},), ptr)
    end
end

function fit_information_decay(mi_curves::AbstractMatrix{<:Real}; lags = nothing, model::AbstractString = "double_exp", horizon::AbstractString = "infinite")
    mb, nn, nl = _to_rm2_f64(mi_curves)
    l = lags === nothing ? collect(Float64, 0:(Int(nl) - 1)) : Float64.(collect(lags))
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    _check(ccall(_sym(:nthwise_impact_fit_decay_matrix), Int32, (Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Cstring, Cstring, Ref{Ptr{Cvoid}}), mb, nn, nl, l, String(model), String(horizon), ref))
    return _extract_impact_result(ref[])
end

function node_roles(imp::AbstractVector{<:Real}, asym::AbstractVector{<:Real})::Vector{Float64}
    iv, av = Float64.(collect(imp)), Float64.(collect(asym))
    length(iv) == length(av) || throw(ArgumentError("imp and asym must have equal length"))
    out = Vector{Float64}(undef, length(iv))
    _check(ccall(_sym(:nthwise_impact_node_roles), Int32, (Ptr{Float64}, Ptr{Float64}, Csize_t, Ptr{Float64}), iv, av, Csize_t(length(iv)), out))
    return out
end

function node_roles_partitioned(imp::AbstractMatrix{<:Real}, asym::AbstractMatrix{<:Real})::Vector{Float64}
    im, np, nn = _to_rm2_f64(imp)
    am, np2, nn2 = _to_rm2_f64(asym)
    (np == np2 && nn == nn2) || throw(ArgumentError("imp and asym shapes must match"))
    out = Vector{Float64}(undef, Int(nn))
    _check(ccall(_sym(:nthwise_impact_node_roles_partitioned), Int32, (Ptr{Float64}, Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}), im, am, np, nn, out))
    return out
end

node_roles(imp::AbstractMatrix{<:Real}, asym::AbstractMatrix{<:Real})::Vector{Float64} =
    node_roles_partitioned(imp, asym)

function exact_markov_information_decay(transition_matrix::AbstractMatrix{<:Real}, state_table::AbstractMatrix{<:Integer}, lags::AbstractVector{<:Integer} = 0:29; initial_dist = nothing, mode::AbstractString = "node_to_system")::Matrix{Float64}
    tm, ns, _ = _to_rm2_f64(transition_matrix)
    st, _, nn = _to_rm2_i64(state_table)
    init = initial_dist === nothing ? Float64[] : Float64.(collect(initial_dist))
    lg = Csize_t.(collect(lags))
    out = Vector{Float64}(undef, Int(nn) * length(lg))
    _check(ccall(_sym(:nthwise_impact_exact_markov_decay), Int32, (Ptr{Float64}, Csize_t, Ptr{Int64}, Csize_t, Ptr{Float64}, Ptr{Csize_t}, Csize_t, Cstring, Ptr{Float64}), tm, ns, st, nn, isempty(init) ? C_NULL : init, lg, Csize_t(length(lg)), String(mode), out))
    return _from_rm2(out, nn, length(lg))
end

function exact_markov_information_impact(transition_matrix::AbstractMatrix{<:Real}, state_table::AbstractMatrix{<:Integer}, lags::AbstractVector{<:Integer} = 0:29; initial_dist = nothing, mode::AbstractString = "node_to_system", model::AbstractString = "double_exp", horizon::AbstractString = "infinite", partition = nothing)
    if partition !== nothing
        return exact_markov_partitioned_information_impact(transition_matrix, state_table, partition, lags; initial_dist = initial_dist, mode = mode, model = model, horizon = horizon)
    end
    tm, ns, _ = _to_rm2_f64(transition_matrix)
    st, _, nn = _to_rm2_i64(state_table)
    init = initial_dist === nothing ? Float64[] : Float64.(collect(initial_dist))
    lg = Csize_t.(collect(lags))
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    _check(ccall(_sym(:nthwise_impact_exact_markov), Int32, (Ptr{Float64}, Csize_t, Ptr{Int64}, Csize_t, Ptr{Float64}, Ptr{Csize_t}, Csize_t, Cstring, Cstring, Cstring, Ref{Ptr{Cvoid}}), tm, ns, st, nn, isempty(init) ? C_NULL : init, lg, Csize_t(length(lg)), String(mode), String(model), String(horizon), ref))
    return _extract_impact_result(ref[])
end

function exact_markov_partitioned_information_impact(transition_matrix::AbstractMatrix{<:Real}, state_table::AbstractMatrix{<:Integer}, partition::AbstractVector{<:Integer}, lags::AbstractVector{<:Integer} = 0:29; initial_dist = nothing, mode::AbstractString = "node_to_system", model::AbstractString = "double_exp", horizon::AbstractString = "infinite")
    tm, ns, _ = _to_rm2_f64(transition_matrix)
    st, _, nn = _to_rm2_i64(state_table)
    part = Int64.(collect(partition))
    init = initial_dist === nothing ? Float64[] : Float64.(collect(initial_dist))
    lg = Csize_t.(collect(lags))
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    _check(ccall(_sym(:nthwise_impact_exact_markov_partitioned), Int32, (Ptr{Float64}, Csize_t, Ptr{Int64}, Csize_t, Ptr{Int64}, Ptr{Float64}, Ptr{Csize_t}, Csize_t, Cstring, Cstring, Cstring, Ref{Ptr{Cvoid}}), tm, ns, st, nn, part, isempty(init) ? C_NULL : init, lg, Csize_t(length(lg)), String(mode), String(model), String(horizon), ref))
    return _extract_partitioned_impact_result(ref[])
end

function discrete_information_decay(data::AbstractMatrix{<:Integer}, lags::AbstractVector{<:Integer} = 0:15; target_idxs = nothing, source_idxs = nothing, mode::AbstractString = "node_to_system", bias_correction::Bool = false)::Matrix{Float64}
    db, nv, ns = _to_rm2_i64(data)
    lg = Csize_t.(collect(lags))
    tv, tp, tl = _idx0_opt(target_idxs)
    sv, sp, sl = _idx0_opt(source_idxs)
    n_out = target_idxs === nothing ? Int(nv) : length(tv)
    out = Vector{Float64}(undef, n_out * length(lg))
    GC.@preserve tv sv begin
        _check(ccall(_sym(:nthwise_impact_discrete_decay), Int32, (Ptr{Int64}, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Cstring, Bool, Ptr{Float64}), db, nv, ns, lg, Csize_t(length(lg)), tp, tl, sp, sl, String(mode), bias_correction, out))
    end
    return _from_rm2(out, n_out, length(lg))
end

function discrete_information_impact(data::AbstractMatrix{<:Integer}, lags::AbstractVector{<:Integer} = 0:15; target_idxs = nothing, source_idxs = nothing, mode::AbstractString = "node_to_system", model::AbstractString = "double_exp", horizon::AbstractString = "infinite", bias_correction::Bool = false)
    db, nv, ns = _to_rm2_i64(data)
    lg = Csize_t.(collect(lags))
    tv, tp, tl = _idx0_opt(target_idxs)
    sv, sp, sl = _idx0_opt(source_idxs)
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve tv sv begin
        _check(ccall(_sym(:nthwise_impact_discrete), Int32, (Ptr{Int64}, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Cstring, Cstring, Cstring, Bool, Ref{Ptr{Cvoid}}), db, nv, ns, lg, Csize_t(length(lg)), tp, tl, sp, sl, String(mode), String(model), String(horizon), bias_correction, ref))
    end
    return _extract_impact_result(ref[])
end

function partitioned_information_impact(
    data::AbstractMatrix{<:Integer},
    partition::AbstractVector{<:Integer};
    lags = 0:15,
    target_idxs = nothing,
    source_idxs = nothing,
    mode::AbstractString = "node_to_system",
    model::AbstractString = "double_exp",
    horizon::AbstractString = "infinite",
    bias_correction::Bool = false,
    min_samples::Integer = 20,
)
    db, nv, ns = _to_rm2_i64(data)
    part = Int64.(collect(partition))
    lg = Csize_t.(collect(lags))
    tv, tp, tl = _idx0_opt(target_idxs)
    sv, sp, sl = _idx0_opt(source_idxs)
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve tv sv begin
        _check(ccall(_sym(:nthwise_impact_discrete_partitioned), Int32, (Ptr{Int64}, Csize_t, Csize_t, Ptr{Int64}, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Cstring, Cstring, Cstring, Bool, Csize_t, Ref{Ptr{Cvoid}}), db, nv, ns, part, lg, Csize_t(length(lg)), tp, tl, sp, sl, String(mode), String(model), String(horizon), bias_correction, Csize_t(min_samples), ref))
    end
    return _extract_partitioned_impact_result(ref[])
end

function gaussian_information_decay(data::AbstractMatrix{<:Real}, lags::AbstractVector{<:Integer} = 1:16; target_idxs = nothing, source_idxs = nothing, mode::AbstractString = "node_to_system")::Matrix{Float64}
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

function gaussian_information_impact(data::AbstractMatrix{<:Real}, lags::AbstractVector{<:Integer} = 1:16; target_idxs = nothing, source_idxs = nothing, mode::AbstractString = "node_to_system", model::AbstractString = "double_exp", horizon::AbstractString = "infinite")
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

function knn_information_decay(data::AbstractMatrix{<:Real}, lags::AbstractVector{<:Integer} = 1:16; k::Integer = 3, target_idxs = nothing, source_idxs = nothing, mode::AbstractString = "node_to_system", algorithm::Integer = 1, p::Real = Inf)::Matrix{Float64}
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

function knn_information_impact(data::AbstractMatrix{<:Real}, lags::AbstractVector{<:Integer} = 1:16; k::Integer = 3, target_idxs = nothing, source_idxs = nothing, mode::AbstractString = "node_to_system", model::AbstractString = "double_exp", horizon::AbstractString = "infinite", algorithm::Integer = 1, p::Real = Inf)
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

function _normalize_conditional_snapshots(conditional::AbstractDict, snapshots::AbstractDict)
    Set(keys(conditional)) == Set(keys(snapshots)) || throw(ArgumentError("Conditional and snapshot keys must match"))
    ks = collect(keys(conditional))
    tensors = [conditional[k] for k in ks]
    probs = Float64[Float64(snapshots[k]) for k in ks]
    return tensors, probs
end

function _normalize_conditional_snapshots(conditional::AbstractVector{<:AbstractArray{<:Real, 3}}, snapshots::AbstractVector{<:Real})
    length(conditional) == length(snapshots) || throw(ArgumentError("Conditional tensors and snapshot probabilities must have equal length"))
    return conditional, Float64.(collect(snapshots))
end

function mutual_information_decay(conditional, snapshots)
    tensors, probs = _normalize_conditional_snapshots(conditional, snapshots)
    c4d, nsnaps, nl, nn, nst = _pack_conditionals_4d(tensors)
    px_buf = Vector{Float64}(undef, Int(nl * nn * nst))
    mi_buf = Vector{Float64}(undef, Int(nl * nn))
    _check(ccall(_sym(:nthwise_impact_mi_decay_from_conditional), Int32, (Ptr{Float64}, Csize_t, Csize_t, Csize_t, Csize_t, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}), c4d, nsnaps, nl, nn, nst, probs, px_buf, mi_buf))
    return (px = _from_rm3(px_buf, nl, nn, nst), mi = _from_rm2(mi_buf, nl, nn))
end

function pt_bayescount(probs::AbstractVector{<:Real}, nt::Integer)::Float64
    p = Float64.(collect(probs))
    out = Ref{Float64}(0.0)
    _check(ccall(_sym(:nthwise_impact_pt_bayescount), Int32, (Ptr{Float64}, Csize_t, Csize_t, Ref{Float64}), p, Csize_t(length(p)), Csize_t(nt), out))
    return out[]
end

function panzeri_treves_decay_bias(px::AbstractArray{<:Real, 3}, conditional, repeats::Integer)::Matrix{Float64}
    tensors = conditional isa AbstractDict ? collect(values(conditional)) : conditional
    px_buf, nl, nn, nst = _to_rm3_f64(px)
    c4d, nsnaps, nl2, nn2, nst2 = _pack_conditionals_4d(tensors)
    (nl == nl2 && nn == nn2 && nst == nst2) || throw(ArgumentError("px shape must match conditional tensor shape"))
    out = Vector{Float64}(undef, Int(nl * nn))
    _check(ccall(_sym(:nthwise_impact_panzeri_treves_decay_bias), Int32, (Ptr{Float64}, Ptr{Float64}, Csize_t, Csize_t, Csize_t, Csize_t, Csize_t, Ptr{Float64}), px_buf, c4d, nsnaps, nl, nn, nst, Csize_t(repeats), out))
    return _from_rm2(out, nl, nn)
end

function information_impact_from_conditional(
    conditional,
    snapshots;
    repeats::Union{Nothing, Integer} = nothing,
    lags = nothing,
    model::AbstractString = "double_exp",
    horizon::AbstractString = "infinite",
)
    tensors, probs = _normalize_conditional_snapshots(conditional, snapshots)
    c4d, nsnaps, nl, nn, nst = _pack_conditionals_4d(tensors)
    lg = lags === nothing ? Float64[] : Float64.(collect(lags))
    px_buf = Vector{Float64}(undef, Int(nl * nn * nst))
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    _check(ccall(_sym(:nthwise_impact_from_conditional), Int32, (Ptr{Float64}, Ptr{Float64}, Csize_t, Csize_t, Csize_t, Csize_t, Bool, Csize_t, Ptr{Float64}, Cstring, Cstring, Ref{Ptr{Cvoid}}, Ptr{Float64}), c4d, probs, nsnaps, nl, nn, nst, repeats !== nothing, repeats === nothing ? Csize_t(0) : Csize_t(repeats), isempty(lg) ? C_NULL : lg, String(model), String(horizon), ref, px_buf))
    res = _extract_impact_result(ref[])
    return merge(res, (px = _from_rm3(px_buf, nl, nn, nst),))
end

function hellinger_distance_curve(p1::AbstractArray{<:Real, 3}, p2::AbstractArray{<:Real, 3})::Matrix{Float64}
    size(p1) == size(p2) || throw(ArgumentError("p1 and p2 shapes must match"))
    b1, nl, nn, ns = _to_rm3_f64(p1)
    b2, _, _, _ = _to_rm3_f64(p2)
    out = Vector{Float64}(undef, Int(nl * nn))
    _check(ccall(_sym(:nthwise_impact_hellinger_distance_curve), Int32, (Ptr{Float64}, Ptr{Float64}, Csize_t, Csize_t, Csize_t, Ptr{Float64}), b1, b2, nl, nn, ns, out))
    return _from_rm2(out, nl, nn)
end

const hellinger_distance = hellinger_distance_curve

function causal_impact(p_nudge::AbstractArray{<:Real, 3}, p_ctrl::AbstractArray{<:Real, 3}; lags = nothing, model::AbstractString = "double_exp", horizon::AbstractString = "infinite", bits::Bool = true)
    size(p_nudge) == size(p_ctrl) || throw(ArgumentError("p_nudge and p_ctrl shapes must match"))
    b1, nl, nn, ns = _to_rm3_f64(p_nudge)
    b2, _, _, _ = _to_rm3_f64(p_ctrl)
    lg = lags === nothing ? Float64[] : Float64.(collect(lags))
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    _check(ccall(_sym(:nthwise_impact_causal_impact), Int32, (Ptr{Float64}, Ptr{Float64}, Csize_t, Csize_t, Csize_t, Ptr{Float64}, Cstring, Cstring, Bool, Ref{Ptr{Cvoid}}), b1, b2, nl, nn, ns, isempty(lg) ? C_NULL : lg, String(model), String(horizon), bits, ref))
    ptr = ref[]
    try
        imp, asym, mse = Ref(0.0), Ref(0.0), Ref(0.0)
        nl_r, nn_r, np_r = Ref(Csize_t(0)), Ref(Csize_t(0)), Ref(Csize_t(0))
        _check(ccall(_sym(:nthwise_causal_impact_result_info), Int32, (Ptr{Cvoid}, Ref{Float64}, Ref{Float64}, Ref{Float64}, Ref{Csize_t}, Ref{Csize_t}, Ref{Csize_t}), ptr, imp, asym, mse, nl_r, nn_r, np_r))
        params = Vector{Float64}(undef, Int(np_r[]))
        fitted = Vector{Float64}(undef, Int(nl_r[]))
        kl_node = Vector{Float64}(undef, Int(nl_r[] * nn_r[]))
        kl_tot = Vector{Float64}(undef, Int(nl_r[]))
        _check(ccall(_sym(:nthwise_causal_impact_result_copy), Int32, (Ptr{Cvoid}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}), ptr, params, fitted, kl_node, kl_tot))
        return (
            impact = imp[],
            asymptotic = asym[],
            mse = mse[],
            params = params,
            fitted = fitted,
            kl_per_node = _from_rm2(kl_node, nl_r[], nn_r[]),
            kl_total = kl_tot,
        )
    finally
        ccall(_sym(:nthwise_causal_impact_result_free), Cvoid, (Ptr{Cvoid},), ptr)
    end
end

export fit_decay_curve,
    fit_information_decay,
    node_roles,
    node_roles_partitioned,
    exact_markov_information_decay,
    exact_markov_information_impact,
    exact_markov_partitioned_information_impact,
    partitioned_information_impact,
    discrete_information_decay,
    discrete_information_impact,
    gaussian_information_decay,
    gaussian_information_impact,
    knn_information_decay,
    knn_information_impact,
    mutual_information_decay,
    pt_bayescount,
    panzeri_treves_decay_bias,
    hellinger_distance,
    hellinger_distance_curve,
    causal_impact,
    information_impact_from_conditional

end # module Impact
