module Neural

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
    _mark_handle_created!,
    CIDepResult,
    FlowConfig,
    TrainConfig

mutable struct NormalizingFlow
    ptr::Ptr{Cvoid}
    function NormalizingFlow(ptr::Ptr{Cvoid})
        _mark_handle_created!()
        f = new(ptr)
        finalizer(f) do obj
            if obj.ptr != C_NULL
                ccall(_sym(:nthwise_flow_free), Cvoid, (Ptr{Cvoid},), obj.ptr)
                obj.ptr = C_NULL
            end
        end
        return f
    end
end

function NormalizingFlow(dim::Integer; dim_context::Integer = 0, config::FlowConfig = FlowConfig())
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    cfg_ref = Ref(config)
    _check(ccall(_sym(:nthwise_flow_new), Int32, (Csize_t, Csize_t, Ref{FlowConfig}, Ref{Ptr{Cvoid}}), Csize_t(dim), Csize_t(dim_context), cfg_ref, ref))
    return NormalizingFlow(ref[])
end

flow_dim(f::NormalizingFlow) = Int(ccall(_sym(:nthwise_flow_dim), Csize_t, (Ptr{Cvoid},), f.ptr))
flow_dim_context(f::NormalizingFlow) = Int(ccall(_sym(:nthwise_flow_dim_context), Csize_t, (Ptr{Cvoid},), f.ptr))

function fit!(f::NormalizingFlow, data::AbstractMatrix{<:Real}; context = nothing, config::TrainConfig = TrainConfig())
    db, ns, _ = _to_rm2_f64(data)
    cb, cp = context === nothing ? (Float64[], Ptr{Float64}(C_NULL)) : begin
        b, _, _ = _to_rm2_f64(context)
        b, pointer(b)
    end
    tcfg = Ref(config)
    GC.@preserve cb begin
        _check(ccall(_sym(:nthwise_flow_fit), Int32, (Ptr{Cvoid}, Ptr{Float64}, Csize_t, Ptr{Float64}, Ref{TrainConfig}), f.ptr, db, ns, cp, tcfg))
    end
    return f
end

function log_prob(f::NormalizingFlow, data::AbstractMatrix{<:Real}; context = nothing)::Vector{Float64}
    db, ns, _ = _to_rm2_f64(data)
    cb, cp = context === nothing ? (Float64[], Ptr{Float64}(C_NULL)) : begin
        b, _, _ = _to_rm2_f64(context)
        b, pointer(b)
    end
    out = Vector{Float64}(undef, Int(ns))
    GC.@preserve cb begin
        _check(ccall(_sym(:nthwise_flow_log_prob), Int32, (Ptr{Cvoid}, Ptr{Float64}, Csize_t, Ptr{Float64}, Ptr{Float64}), f.ptr, db, ns, cp, out))
    end
    return out
end

function evaluate(f::NormalizingFlow, data::AbstractMatrix{<:Real}; context = nothing)
    db, ns, _ = _to_rm2_f64(data)
    cb, cp = context === nothing ? (Float64[], Ptr{Float64}(C_NULL)) : begin
        b, _, _ = _to_rm2_f64(context)
        b, pointer(b)
    end
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, Int(ns))
    GC.@preserve cb begin
        _check(ccall(_sym(:nthwise_flow_evaluate), Int32, (Ptr{Cvoid}, Ptr{Float64}, Csize_t, Ptr{Float64}, Ref{Float64}, Ptr{Float64}), f.ptr, db, ns, cp, avg, loc))
    end
    return (local_values = loc, avg = avg[])
end

function sample(f::NormalizingFlow, n_samples::Integer; context = nothing, seed::Integer = 0)::Matrix{Float64}
    d = flow_dim(f)
    cb, cp = context === nothing ? (Float64[], Ptr{Float64}(C_NULL)) : begin
        b, _, _ = _to_rm2_f64(context)
        b, pointer(b)
    end
    out = Vector{Float64}(undef, Int(n_samples) * d)
    GC.@preserve cb begin
        _check(ccall(_sym(:nthwise_flow_sample), Int32, (Ptr{Cvoid}, Csize_t, Ptr{Float64}, UInt64, Ptr{Float64}), f.ptr, Csize_t(n_samples), cp, UInt64(seed), out))
    end
    return _from_rm2(out, n_samples, d)
end

function _opt_test(data_test, nv::Csize_t)
    if data_test === nothing
        return Float64[], Ptr{Float64}(C_NULL), Csize_t(0)
    end
    tb, nt, c = _to_rm2_f64(data_test)
    c == nv || throw(ArgumentError("data_test columns must match data columns"))
    return tb, pointer(tb), nt
end

function differential_entropy(idxs, data::AbstractMatrix{<:Real}; data_test = nothing, flow_config::FlowConfig = FlowConfig(), train_config::TrainConfig = TrainConfig())
    id = _idx0(idxs)
    db, ns, nv = _to_rm2_f64(data)
    tb, tp, nt = _opt_test(data_test, nv)
    n_eval = data_test === nothing ? Int(ns) : Int(nt)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, n_eval)
    fref = Ref{Ptr{Cvoid}}(C_NULL)
    fc, tc = Ref(flow_config), Ref(train_config)
    GC.@preserve tb begin
        _check(ccall(_sym(:nthwise_neural_differential_entropy), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Csize_t, Ref{FlowConfig}, Ref{TrainConfig}, Ref{Float64}, Ptr{Float64}, Ref{Ptr{Cvoid}}), id, Csize_t(length(id)), db, ns, nv, tp, nt, fc, tc, avg, loc, fref))
    end
    return (local_values = loc, avg = avg[], flow = NormalizingFlow(fref[]))
end

function conditional_entropy(idxs_x, idxs_y, data::AbstractMatrix{<:Real}; data_test = nothing, flow_config::FlowConfig = FlowConfig(), train_config::TrainConfig = TrainConfig())
    ix, iy = _idx0(idxs_x), _idx0(idxs_y)
    db, ns, nv = _to_rm2_f64(data)
    tb, tp, nt = _opt_test(data_test, nv)
    n_eval = data_test === nothing ? Int(ns) : Int(nt)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, n_eval)
    fref = Ref{Ptr{Cvoid}}(C_NULL)
    fc, tc = Ref(flow_config), Ref(train_config)
    GC.@preserve tb begin
        _check(ccall(_sym(:nthwise_neural_conditional_entropy), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Csize_t, Ref{FlowConfig}, Ref{TrainConfig}, Ref{Float64}, Ptr{Float64}, Ref{Ptr{Cvoid}}), ix, Csize_t(length(ix)), iy, Csize_t(length(iy)), db, ns, nv, tp, nt, fc, tc, avg, loc, fref))
    end
    return (local_values = loc, avg = avg[], flow = NormalizingFlow(fref[]))
end

function mutual_information(idxs_x, idxs_y, data::AbstractMatrix{<:Real}; data_test = nothing, flow_config::FlowConfig = FlowConfig(), train_config::TrainConfig = TrainConfig())
    ix, iy = _idx0(idxs_x), _idx0(idxs_y)
    db, ns, nv = _to_rm2_f64(data)
    tb, tp, nt = _opt_test(data_test, nv)
    n_eval = data_test === nothing ? Int(ns) : Int(nt)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, n_eval)
    fc, tc = Ref(flow_config), Ref(train_config)
    GC.@preserve tb begin
        _check(ccall(_sym(:nthwise_neural_mutual_information), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Csize_t, Ref{FlowConfig}, Ref{TrainConfig}, Ref{Float64}, Ptr{Float64}), ix, Csize_t(length(ix)), iy, Csize_t(length(iy)), db, ns, nv, tp, nt, fc, tc, avg, loc))
    end
    return (local_values = loc, avg = avg[])
end

function conditional_mutual_information(idxs_x, idxs_y, idxs_z, data::AbstractMatrix{<:Real}; data_test = nothing, flow_config::FlowConfig = FlowConfig(), train_config::TrainConfig = TrainConfig())
    ix, iy, iz = _idx0(idxs_x), _idx0(idxs_y), _idx0(idxs_z)
    db, ns, nv = _to_rm2_f64(data)
    tb, tp, nt = _opt_test(data_test, nv)
    n_eval = data_test === nothing ? Int(ns) : Int(nt)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, n_eval)
    fc, tc = Ref(flow_config), Ref(train_config)
    GC.@preserve tb begin
        _check(ccall(_sym(:nthwise_neural_conditional_mutual_information), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Csize_t, Ref{FlowConfig}, Ref{TrainConfig}, Ref{Float64}, Ptr{Float64}), ix, Csize_t(length(ix)), iy, Csize_t(length(iy)), iz, Csize_t(length(iz)), db, ns, nv, tp, nt, fc, tc, avg, loc))
    end
    return (local_values = loc, avg = avg[])
end

function kullback_leibler_divergence(flow_posterior::NormalizingFlow, flow_prior::NormalizingFlow; n_samples::Integer = 1000, seed::Integer = 0)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, Int(n_samples))
    _check(ccall(_sym(:nthwise_neural_kl_divergence), Int32, (Ptr{Cvoid}, Ptr{Cvoid}, Csize_t, UInt64, Ref{Float64}, Ptr{Float64}), flow_posterior.ptr, flow_prior.ptr, Csize_t(n_samples), UInt64(seed), avg, loc))
    return (local_values = loc, avg = avg[])
end

function _neural_multi(sym::Symbol, idxs, data::AbstractMatrix{<:Real}; data_test = nothing, flow_config::FlowConfig = FlowConfig(), train_config::TrainConfig = TrainConfig())
    id = _idx0(idxs)
    db, ns, nv = _to_rm2_f64(data)
    tb, tp, nt = _opt_test(data_test, nv)
    n_eval = data_test === nothing ? Int(ns) : Int(nt)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, n_eval)
    fc, tc = Ref(flow_config), Ref(train_config)
    GC.@preserve tb begin
        _check(ccall(_sym(sym), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Csize_t, Ref{FlowConfig}, Ref{TrainConfig}, Ref{Float64}, Ptr{Float64}), id, Csize_t(length(id)), db, ns, nv, tp, nt, fc, tc, avg, loc))
    end
    return (local_values = loc, avg = avg[])
end

total_correlation(idxs, data::AbstractMatrix{<:Real}; kwargs...) = _neural_multi(:nthwise_neural_total_correlation, idxs, data; kwargs...)
dual_total_correlation(idxs, data::AbstractMatrix{<:Real}; kwargs...) = _neural_multi(:nthwise_neural_dual_total_correlation, idxs, data; kwargs...)
s_information(idxs, data::AbstractMatrix{<:Real}; kwargs...) = _neural_multi(:nthwise_neural_s_information, idxs, data; kwargs...)
o_information(idxs, data::AbstractMatrix{<:Real}; kwargs...) = _neural_multi(:nthwise_neural_o_information, idxs, data; kwargs...)
description_complexity(idxs, data::AbstractMatrix{<:Real}; kwargs...) = _neural_multi(:nthwise_neural_description_complexity, idxs, data; kwargs...)
co_information(idxs, data::AbstractMatrix{<:Real}; kwargs...) = _neural_multi(:nthwise_neural_co_information, idxs, data; kwargs...)

function higher_order_information(idxs, data::AbstractMatrix{<:Real}; data_test = nothing, flow_config::FlowConfig = FlowConfig(), train_config::TrainConfig = TrainConfig())
    id = _idx0(idxs)
    db, ns, nv = _to_rm2_f64(data)
    tb, tp, nt = _opt_test(data_test, nv)
    fc, tc = Ref(flow_config), Ref(train_config)
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve tb begin
        _check(ccall(_sym(:nthwise_neural_higher_order_information), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Csize_t, Ref{FlowConfig}, Ref{TrainConfig}, Ref{Ptr{Cvoid}}), id, Csize_t(length(id)), db, ns, nv, tp, nt, fc, tc, ref))
    end
    ptr = ref[]
    try
        n = Int(ccall(_sym(:nthwise_higher_order_n_samples), Csize_t, (Ptr{Cvoid},), ptr))
        tc_a, dtc_a, si_a, oi_a = Ref(0.0), Ref(0.0), Ref(0.0), Ref(0.0)
        _check(ccall(_sym(:nthwise_higher_order_get_avgs), Int32, (Ptr{Cvoid}, Ref{Float64}, Ref{Float64}, Ref{Float64}, Ref{Float64}), ptr, tc_a, dtc_a, si_a, oi_a))
        tc_p, dtc_p, si_p, oi_p = Vector{Float64}(undef, n), Vector{Float64}(undef, n), Vector{Float64}(undef, n), Vector{Float64}(undef, n)
        _check(ccall(_sym(:nthwise_higher_order_copy_ptw), Int32, (Ptr{Cvoid}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}), ptr, tc_p, dtc_p, si_p, oi_p))
        return (
            tc = (local_values = tc_p, avg = tc_a[]),
            dtc = (local_values = dtc_p, avg = dtc_a[]),
            sinfo = (local_values = si_p, avg = si_a[]),
            oinfo = (local_values = oi_p, avg = oi_a[]),
        )
    finally
        ccall(_sym(:nthwise_higher_order_free), Cvoid, (Ptr{Cvoid},), ptr)
    end
end

function partial_entropy_decomposition(data::AbstractMatrix{<:Real}; inputs = nothing, data_test = nothing, flow_config::FlowConfig = FlowConfig(), train_config::TrainConfig = TrainConfig())
    db, ns, nv = _to_rm2_f64(data)
    iv, ip, il = _idx0_opt(inputs)
    tb, tp, nt = _opt_test(data_test, nv)
    fc, tc = Ref(flow_config), Ref(train_config)
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve iv tb begin
        _check(ccall(_sym(:nthwise_neural_ped), Int32, (Ptr{Float64}, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Ref{FlowConfig}, Ref{TrainConfig}, Ref{Ptr{Cvoid}}), db, ns, nv, ip, il, tp, nt, fc, tc, ref))
    end
    return _extract_decomp(ref[])
end

function partial_information_decomposition(inputs, target, data::AbstractMatrix{<:Real}; data_test = nothing, redundancy_function::AbstractString = "mmi", flow_config::FlowConfig = FlowConfig(), train_config::TrainConfig = TrainConfig())
    inp, tgt = _idx0(inputs), _idx0(target)
    db, ns, nv = _to_rm2_f64(data)
    tb, tp, nt = _opt_test(data_test, nv)
    fc, tc = Ref(flow_config), Ref(train_config)
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve tb begin
        _check(ccall(_sym(:nthwise_neural_pid), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Csize_t, Cstring, Ref{FlowConfig}, Ref{TrainConfig}, Ref{Ptr{Cvoid}}), inp, Csize_t(length(inp)), tgt, Csize_t(length(tgt)), db, ns, nv, tp, nt, String(redundancy_function), fc, tc, ref))
    end
    return _extract_decomp(ref[])
end

function integrated_information_decomposition(inputs, target, data::AbstractMatrix{<:Real}; data_test = nothing, redundancy_function::AbstractString = "mmi", flow_config::FlowConfig = FlowConfig(), train_config::TrainConfig = TrainConfig())
    inp, tgt = _idx0(inputs), _idx0(target)
    db, ns, nv = _to_rm2_f64(data)
    tb, tp, nt = _opt_test(data_test, nv)
    fc, tc = Ref(flow_config), Ref(train_config)
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve tb begin
        _check(ccall(_sym(:nthwise_neural_phiid), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Csize_t, Cstring, Ref{FlowConfig}, Ref{TrainConfig}, Ref{Ptr{Cvoid}}), inp, Csize_t(length(inp)), tgt, Csize_t(length(tgt)), db, ns, nv, tp, nt, String(redundancy_function), fc, tc, ref))
    end
    return _extract_decomp(ref[])
end

function idep_partial_information_decomposition(input_0, input_1, target, data::AbstractMatrix{<:Real}; data_test = nothing, flow_config::FlowConfig = FlowConfig(), train_config::TrainConfig = TrainConfig(), n_bins::Union{Nothing, Integer} = nothing, seed::Integer = 0)
    i0, i1, tgt = _idx0(input_0), _idx0(input_1), _idx0(target)
    db, ns, nv = _to_rm2_f64(data)
    tb, tp, nt = _opt_test(data_test, nv)
    fc, tc = Ref(flow_config), Ref(train_config)
    out = Ref{CIDepResult}()
    GC.@preserve tb begin
        _check(ccall(_sym(:nthwise_neural_idep_pid), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Csize_t, Ref{FlowConfig}, Ref{TrainConfig}, Bool, Csize_t, UInt64, Ref{CIDepResult}), i0, Csize_t(length(i0)), i1, Csize_t(length(i1)), tgt, Csize_t(length(tgt)), db, ns, nv, tp, nt, fc, tc, n_bins !== nothing, n_bins === nothing ? Csize_t(0) : Csize_t(n_bins), UInt64(seed), out))
    end
    r = out[]
    return (unq0 = r.unq0, unq1 = r.unq1, red = r.red, syn = r.syn)
end

function initialize_flow(
    dim::Integer;
    dim_context::Integer = 0,
    num_layers::Integer = 3,
    hidden_features::Integer = 32,
    dropout_probability::Real = 0.0,
    seed::Integer = 0,
)::NormalizingFlow
    return NormalizingFlow(
        dim;
        dim_context = dim_context,
        config = FlowConfig(
            num_layers = num_layers,
            hidden_features = hidden_features,
            dropout_probability = dropout_probability,
            seed = seed,
        ),
    )
end

function train_flow(
    flow::NormalizingFlow,
    data::AbstractMatrix{<:Real};
    context = nothing,
    batch_size::Integer = 256,
    lr::Real = 5e-3,
    num_epochs::Integer = 60,
    weight_decay::Real = 1e-5,
    convergence_threshold::Real = 0.0,
    alpha::Real = 0.1,
    verbose::Bool = false,
    seed::Integer = 0,
)::NormalizingFlow
    return fit!(
        flow,
        data;
        context = context,
        config = TrainConfig(
            batch_size = batch_size,
            lr = lr,
            num_epochs = num_epochs,
            weight_decay = weight_decay,
            convergence_threshold = convergence_threshold,
            alpha = alpha,
            verbose = verbose,
            seed = seed,
        ),
    )
end

evaluate_flow(flow::NormalizingFlow, data::AbstractMatrix{<:Real}; context = nothing) =
    evaluate(flow, data; context = context)

function tse_complexity(
    idxs,
    data::AbstractMatrix{<:Real};
    num_samples::Integer = 100,
    data_test = nothing,
    flow_config::FlowConfig = FlowConfig(),
    train_config::TrainConfig = TrainConfig(),
    seed::Integer = 0,
)::Float64
    id = _idx0(idxs)
    db, ns, nv = _to_rm2_f64(data)
    tb, tp, nt = _opt_test(data_test, nv)
    fc, tc = Ref(flow_config), Ref(train_config)
    out = Ref{Float64}(0.0)
    GC.@preserve tb begin
        _check(ccall(_sym(:nthwise_neural_tse_complexity), Int32, (Ptr{Csize_t}, Csize_t, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Csize_t, Ref{FlowConfig}, Ref{TrainConfig}, UInt64, Ref{Float64}), id, Csize_t(length(id)), Csize_t(num_samples), db, ns, nv, tp, nt, fc, tc, UInt64(seed), out))
    end
    return out[]
end

function connected_information(
    idxs,
    data::AbstractMatrix{<:Real};
    data_test = nothing,
    maximum_order::Union{Nothing, Integer} = nothing,
    flow_config::FlowConfig = FlowConfig(),
    train_config::TrainConfig = TrainConfig(),
    n_flow_samples::Integer = 5000,
    n_bins::Union{Nothing, Integer} = nothing,
    seed::Integer = 0,
)::Vector{Float64}
    id = _idx0(idxs)
    db, ns, nv = _to_rm2_f64(data)
    tb, tp, nt = _opt_test(data_test, nv)
    fc, tc = Ref(flow_config), Ref(train_config)
    d = length(id)
    mo = maximum_order === nothing ? d : Int(maximum_order)
    out = Vector{Float64}(undef, max(mo - 1, 0))
    len_ref = Ref{Csize_t}(0)
    GC.@preserve tb begin
        _check(ccall(_sym(:nthwise_neural_connected_information), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Csize_t, Bool, Csize_t, Ref{FlowConfig}, Ref{TrainConfig}, Csize_t, Bool, Csize_t, UInt64, Ptr{Float64}, Ref{Csize_t}), id, Csize_t(d), db, ns, nv, tp, nt, maximum_order !== nothing, maximum_order === nothing ? Csize_t(0) : Csize_t(maximum_order), fc, tc, Csize_t(n_flow_samples), n_bins !== nothing, n_bins === nothing ? Csize_t(0) : Csize_t(n_bins), UInt64(seed), isempty(out) ? C_NULL : out, len_ref))
    end
    return out[1:Int(len_ref[])]
end

function generalized_information_decomposition(
    inputs,
    data_posterior::AbstractMatrix{<:Real},
    data_prior::AbstractMatrix{<:Real};
    data_eval = nothing,
    flow_config::FlowConfig = FlowConfig(),
    train_config::TrainConfig = TrainConfig(),
)
    inp = _idx0(inputs)
    pb, np, nv = _to_rm2_f64(data_posterior)
    qb, nq, nv2 = _to_rm2_f64(data_prior)
    nv == nv2 || throw(ArgumentError("posterior and prior must have identical column counts"))
    eb, ep, ne = _opt_test(data_eval, nv)
    fc, tc = Ref(flow_config), Ref(train_config)
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve eb begin
        _check(ccall(_sym(:nthwise_neural_gid), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Csize_t, Ptr{Float64}, Csize_t, Ref{FlowConfig}, Ref{TrainConfig}, Ref{Ptr{Cvoid}}), inp, Csize_t(length(inp)), pb, np, nv, qb, nq, ep, ne, fc, tc, ref))
    end
    return _extract_decomp(ref[])
end

representational_complexity(avg::AbstractDict; comparator = min)::Float64 =
    _representational_complexity(avg; comparator = comparator)

function alpha_synergistic_entropy(
    idxs,
    data::AbstractMatrix{<:Real},
    alpha::Integer;
    data_test = nothing,
    num_samples::Union{Nothing, Integer} = nothing,
    definition::AbstractString = "min",
    flow_config::FlowConfig = FlowConfig(),
    train_config::TrainConfig = TrainConfig(),
    seed::Integer = 0,
)
    id = _idx0(idxs)
    db, ns, nv = _to_rm2_f64(data)
    tb, tp, nt = _opt_test(data_test, nv)
    n_eval = data_test === nothing ? Int(ns) : Int(nt)
    fc, tc = Ref(flow_config), Ref(train_config)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, n_eval)
    GC.@preserve tb begin
        _check(ccall(_sym(:nthwise_neural_alpha_synergistic_entropy), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Bool, Csize_t, Cstring, Ref{FlowConfig}, Ref{TrainConfig}, UInt64, Ref{Float64}, Ptr{Float64}), id, Csize_t(length(id)), db, ns, nv, tp, nt, Csize_t(alpha), num_samples !== nothing, num_samples === nothing ? Csize_t(0) : Csize_t(num_samples), String(definition), fc, tc, UInt64(seed), avg, loc))
    end
    return (local_values = loc, avg = avg[])
end

function partial_entropy_spectra(
    idxs,
    data::AbstractMatrix{<:Real};
    data_test = nothing,
    num_samples::Union{Nothing, Integer} = nothing,
    definition::AbstractString = "min",
    flow_config::FlowConfig = FlowConfig(),
    train_config::TrainConfig = TrainConfig(),
    seed::Integer = 0,
)
    id = _idx0(idxs)
    db, ns, nv = _to_rm2_f64(data)
    tb, tp, nt = _opt_test(data_test, nv)
    n_eval = data_test === nothing ? Int(ns) : Int(nt)
    d = length(id)
    fc, tc = Ref(flow_config), Ref(train_config)
    avg = Vector{Float64}(undef, d)
    loc = Vector{Float64}(undef, d * n_eval)
    GC.@preserve tb begin
        _check(ccall(_sym(:nthwise_neural_partial_entropy_spectra), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Csize_t, Bool, Csize_t, Cstring, Ref{FlowConfig}, Ref{TrainConfig}, UInt64, Ptr{Float64}, Ptr{Float64}), id, Csize_t(d), db, ns, nv, tp, nt, num_samples !== nothing, num_samples === nothing ? Csize_t(0) : Csize_t(num_samples), String(definition), fc, tc, UInt64(seed), avg, loc))
    end
    return (local_values = _from_rm2(loc, d, n_eval), avg = avg)
end

function partial_kullback_leibler_spectra(
    idxs,
    data_posterior::AbstractMatrix{<:Real},
    data_prior::AbstractMatrix{<:Real};
    data_eval = nothing,
    num_samples::Union{Nothing, Integer} = nothing,
    definition::AbstractString = "min",
    flow_config::FlowConfig = FlowConfig(),
    train_config::TrainConfig = TrainConfig(),
    seed::Integer = 0,
)
    id = _idx0(idxs)
    pb, np, nv = _to_rm2_f64(data_posterior)
    qb, nq, nv2 = _to_rm2_f64(data_prior)
    nv == nv2 || throw(ArgumentError("posterior and prior must have identical column counts"))
    eb, ep, ne = _opt_test(data_eval, nv)
    n_eval = data_eval === nothing ? Int(np) : Int(ne)
    d = length(id)
    fc, tc = Ref(flow_config), Ref(train_config)
    avg = Vector{Float64}(undef, d)
    loc = Vector{Float64}(undef, d * n_eval)
    GC.@preserve eb begin
        _check(ccall(_sym(:nthwise_neural_partial_kl_spectra), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Csize_t, Ptr{Float64}, Csize_t, Bool, Csize_t, Cstring, Ref{FlowConfig}, Ref{TrainConfig}, UInt64, Ptr{Float64}, Ptr{Float64}), id, Csize_t(d), pb, np, nv, qb, nq, ep, ne, num_samples !== nothing, num_samples === nothing ? Csize_t(0) : Csize_t(num_samples), String(definition), fc, tc, UInt64(seed), avg, loc))
    end
    return (local_values = _from_rm2(loc, d, n_eval), avg = avg)
end

function partial_total_correlation_spectra(
    idxs,
    data::AbstractMatrix{<:Real};
    data_test = nothing,
    num_samples::Union{Nothing, Integer} = nothing,
    definition::AbstractString = "min",
    flow_config::FlowConfig = FlowConfig(),
    train_config::TrainConfig = TrainConfig(),
    seed::Integer = 0,
)
    id = _idx0(idxs)
    db, ns, nv = _to_rm2_f64(data)
    tb, tp, nt = _opt_test(data_test, nv)
    n_eval = data_test === nothing ? Int(ns) : Int(nt)
    d = length(id)
    fc, tc = Ref(flow_config), Ref(train_config)
    avg = Vector{Float64}(undef, d)
    loc = Vector{Float64}(undef, d * n_eval)
    GC.@preserve tb begin
        _check(ccall(_sym(:nthwise_neural_partial_tc_spectra), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Csize_t, Bool, Csize_t, Cstring, Ref{FlowConfig}, Ref{TrainConfig}, UInt64, Ptr{Float64}, Ptr{Float64}), id, Csize_t(d), db, ns, nv, tp, nt, num_samples !== nothing, num_samples === nothing ? Csize_t(0) : Csize_t(num_samples), String(definition), fc, tc, UInt64(seed), avg, loc))
    end
    return (local_values = _from_rm2(loc, d, n_eval), avg = avg)
end

function partial_information_spectra(
    inputs,
    target,
    data::AbstractMatrix{<:Real};
    data_test = nothing,
    num_samples::Union{Nothing, Integer} = nothing,
    definition::AbstractString = "min",
    flow_config::FlowConfig = FlowConfig(),
    train_config::TrainConfig = TrainConfig(),
    seed::Integer = 0,
)
    inp, tgt = _idx0(inputs), _idx0(target)
    db, ns, nv = _to_rm2_f64(data)
    tb, tp, nt = _opt_test(data_test, nv)
    n_eval = data_test === nothing ? Int(ns) : Int(nt)
    d = length(inp)
    fc, tc = Ref(flow_config), Ref(train_config)
    avg = Vector{Float64}(undef, d)
    loc = Vector{Float64}(undef, d * n_eval)
    GC.@preserve tb begin
        _check(ccall(_sym(:nthwise_neural_partial_info_spectra), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Csize_t, Bool, Csize_t, Cstring, Ref{FlowConfig}, Ref{TrainConfig}, UInt64, Ptr{Float64}, Ptr{Float64}), inp, Csize_t(d), tgt, Csize_t(length(tgt)), db, ns, nv, tp, nt, num_samples !== nothing, num_samples === nothing ? Csize_t(0) : Csize_t(num_samples), String(definition), fc, tc, UInt64(seed), avg, loc))
    end
    return (local_values = _from_rm2(loc, d, n_eval), avg = avg)
end

function differential_entropy_rate(
    idxs,
    data::AbstractMatrix{<:Real};
    lag::Integer = 1,
    data_test = nothing,
    flow_config::FlowConfig = FlowConfig(),
    train_config::TrainConfig = TrainConfig(),
)
    id = _idx0(idxs)
    db, ns, nv = _to_rm2_f64(data)
    tb, tp, nt = _opt_test(data_test, nv)
    n_eff = max((data_test === nothing ? Int(ns) : Int(nt)) - Int(lag), 0)
    fc, tc = Ref(flow_config), Ref(train_config)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, n_eff)
    fref = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve tb begin
        _check(ccall(_sym(:nthwise_neural_differential_entropy_rate), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Csize_t, Ptr{Float64}, Csize_t, Ref{FlowConfig}, Ref{TrainConfig}, Ref{Float64}, Ptr{Float64}, Ref{Ptr{Cvoid}}), id, Csize_t(length(id)), db, ns, nv, Csize_t(lag), tp, nt, fc, tc, avg, loc, fref))
    end
    return (local_values = loc, avg = avg[], flow = NormalizingFlow(fref[]))
end

function mutual_information_rate(
    idxs_x,
    idxs_y,
    data::AbstractMatrix{<:Real};
    lag::Integer = 1,
    data_test = nothing,
    flow_config::FlowConfig = FlowConfig(),
    train_config::TrainConfig = TrainConfig(),
)
    ix, iy = _idx0(idxs_x), _idx0(idxs_y)
    db, ns, nv = _to_rm2_f64(data)
    tb, tp, nt = _opt_test(data_test, nv)
    n_eff = max((data_test === nothing ? Int(ns) : Int(nt)) - Int(lag), 0)
    fc, tc = Ref(flow_config), Ref(train_config)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, n_eff)
    GC.@preserve tb begin
        _check(ccall(_sym(:nthwise_neural_mutual_information_rate), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Csize_t, Ptr{Float64}, Csize_t, Ref{FlowConfig}, Ref{TrainConfig}, Ref{Float64}, Ptr{Float64}), ix, Csize_t(length(ix)), iy, Csize_t(length(iy)), db, ns, nv, Csize_t(lag), tp, nt, fc, tc, avg, loc))
    end
    return (local_values = loc, avg = avg[])
end

function _neural_rate(
    sym::Symbol,
    idxs,
    data::AbstractMatrix{<:Real};
    lag::Integer = 1,
    data_test = nothing,
    flow_config::FlowConfig = FlowConfig(),
    train_config::TrainConfig = TrainConfig(),
)
    id = _idx0(idxs)
    db, ns, nv = _to_rm2_f64(data)
    tb, tp, nt = _opt_test(data_test, nv)
    n_eff = max((data_test === nothing ? Int(ns) : Int(nt)) - Int(lag), 0)
    fc, tc = Ref(flow_config), Ref(train_config)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, n_eff)
    GC.@preserve tb begin
        _check(ccall(_sym(sym), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Csize_t, Ptr{Float64}, Csize_t, Ref{FlowConfig}, Ref{TrainConfig}, Ref{Float64}, Ptr{Float64}), id, Csize_t(length(id)), db, ns, nv, Csize_t(lag), tp, nt, fc, tc, avg, loc))
    end
    return (local_values = loc, avg = avg[])
end

total_correlation_rate(idxs, data::AbstractMatrix{<:Real}; kwargs...) = _neural_rate(:nthwise_neural_total_correlation_rate, idxs, data; kwargs...)
dual_total_correlation_rate(idxs, data::AbstractMatrix{<:Real}; kwargs...) = _neural_rate(:nthwise_neural_dual_total_correlation_rate, idxs, data; kwargs...)
s_information_rate(idxs, data::AbstractMatrix{<:Real}; kwargs...) = _neural_rate(:nthwise_neural_s_information_rate, idxs, data; kwargs...)
o_information_rate(idxs, data::AbstractMatrix{<:Real}; kwargs...) = _neural_rate(:nthwise_neural_o_information_rate, idxs, data; kwargs...)

function information_decay(
    data::AbstractMatrix{<:Real};
    lags = 1:16,
    target_idxs = nothing,
    source_idxs = nothing,
    mode::AbstractString = "node_to_system",
    flow_config::FlowConfig = FlowConfig(),
    train_config::TrainConfig = TrainConfig(),
)::Matrix{Float64}
    db, ns, nv = _to_rm2_f64(data)
    lg = Csize_t.(collect(lags))
    tv, tp, tl = _idx0_opt(target_idxs)
    sv, sp, sl = _idx0_opt(source_idxs)
    n_out = target_idxs === nothing ? Int(nv) : length(tv)
    fc, tc = Ref(flow_config), Ref(train_config)
    out = Vector{Float64}(undef, n_out * length(lg))
    GC.@preserve tv sv begin
        _check(ccall(_sym(:nthwise_impact_neural_decay), Int32, (Ptr{Float64}, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Cstring, Ref{FlowConfig}, Ref{TrainConfig}, Ptr{Float64}), db, ns, nv, lg, Csize_t(length(lg)), tp, tl, sp, sl, String(mode), fc, tc, out))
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
    flow_config::FlowConfig = FlowConfig(),
    train_config::TrainConfig = TrainConfig(),
)
    db, ns, nv = _to_rm2_f64(data)
    lg = Csize_t.(collect(lags))
    tv, tp, tl = _idx0_opt(target_idxs)
    sv, sp, sl = _idx0_opt(source_idxs)
    fc, tc = Ref(flow_config), Ref(train_config)
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve tv sv begin
        _check(ccall(_sym(:nthwise_impact_neural), Int32, (Ptr{Float64}, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Cstring, Cstring, Cstring, Ref{FlowConfig}, Ref{TrainConfig}, Ref{Ptr{Cvoid}}), db, ns, nv, lg, Csize_t(length(lg)), tp, tl, sp, sl, String(mode), String(model), String(horizon), fc, tc, ref))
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
    flow_config::FlowConfig = FlowConfig(),
    train_config::TrainConfig = TrainConfig(),
)::Vector{Float64}
    db, ns, nv = _to_rm2_f64(data)
    lg = Csize_t.(collect(lags))
    tv, tp, tl = _idx0_opt(target_idxs)
    sv, sp, sl = _idx0_opt(source_idxs)
    n_out = target_idxs === nothing ? Int(nv) : length(tv)
    fc, tc = Ref(flow_config), Ref(train_config)
    out = Vector{Float64}(undef, n_out)
    GC.@preserve tv sv begin
        _check(ccall(_sym(:nthwise_impact_neural_asymptotic), Int32, (Ptr{Float64}, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Cstring, Cstring, Ref{FlowConfig}, Ref{TrainConfig}, Ptr{Float64}), db, ns, nv, lg, Csize_t(length(lg)), tp, tl, sp, sl, String(mode), String(model), fc, tc, out))
    end
    return out
end

export FlowConfig,
    TrainConfig,
    NormalizingFlow,
    initialize_flow,
    train_flow,
    evaluate_flow,
    flow_dim,
    flow_dim_context,
    fit!,
    log_prob,
    evaluate,
    sample,
    differential_entropy,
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
    higher_order_information,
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
    differential_entropy_rate,
    mutual_information_rate,
    total_correlation_rate,
    dual_total_correlation_rate,
    s_information_rate,
    o_information_rate,
    information_decay,
    information_impact,
    asymptotic_information

end # module Neural
