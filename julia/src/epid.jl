module EPID

using ..Nthwise:
    _sym,
    _check,
    _to_rm2_i64,
    _from_rm2,
    _idx0_opt,
    _format_atom_label,
    CAcibSummary,
    CAmalgamatedPid,
    CEpidPairSummary

function acib_embedding(
    source::AbstractVector{<:Integer},
    target::AbstractVector{<:Integer},
    remainder::AbstractMatrix{<:Integer};
    k_max::Integer = 12,
    k_min::Integer = 2,
    alpha::Real = 0.5,
    loss_tol::Real = 0.05,
    max_iter::Integer = 40,
)
    s = Int64.(collect(source))
    t = Int64.(collect(target))
    rb, nrem, ns = _to_rm2_i64(remainder)
    (length(s) == Int(ns) && length(t) == Int(ns)) || throw(ArgumentError("source, target, and remainder must have equal sample counts"))
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    _check(ccall(_sym(:nthwise_epid_acib_embedding), Int32, (Ptr{Int64}, Ptr{Int64}, Ptr{Int64}, Csize_t, Csize_t, Csize_t, Csize_t, Float64, Float64, Csize_t, Ref{Ptr{Cvoid}}), s, t, rb, nrem, ns, Csize_t(k_max), Csize_t(k_min), Float64(alpha), Float64(loss_tol), Csize_t(max_iter), ref))
    ptr = ref[]
    try
        sum_ref = Ref{CAcibSummary}()
        _check(ccall(_sym(:nthwise_acib_result_summary), Int32, (Ptr{Cvoid}, Ref{CAcibSummary}), ptr, sum_ref))
        sm = sum_ref[]
        emb = Vector{Int64}(undef, Int(sm.n_samples))
        _check(ccall(_sym(:nthwise_acib_result_copy_embedding), Int32, (Ptr{Cvoid}, Ptr{Int64}), ptr, emb))
        return (
            embedding = emb,
            k_realized = Int(sm.k_realized),
            n_unique_remainder = Int(sm.n_unique_remainder),
            cmi_full = sm.cmi_full,
            cmi_embedded = sm.cmi_embedded,
            relative_cmi_loss = sm.relative_cmi_loss,
            mi_rem_full = sm.mi_rem_full,
            mi_rem_embedded = sm.mi_rem_embedded,
        )
    finally
        ccall(_sym(:nthwise_acib_result_free), Cvoid, (Ptr{Cvoid},), ptr)
    end
end

function cap_cardinality(vals::AbstractVector{<:Integer}; max_cardinality::Integer = 5)::Vector{Int64}
    v = Int64.(collect(vals))
    out = Vector{Int64}(undef, length(v))
    _check(ccall(_sym(:nthwise_epid_cap_cardinality), Int32, (Ptr{Int64}, Csize_t, Csize_t, Ptr{Int64}), v, Csize_t(length(v)), Csize_t(max_cardinality), out))
    return out
end

function epid_pair(
    data::AbstractMatrix{<:Integer},
    source_idx::Integer,
    target_idx::Integer;
    remainder_idxs = nothing,
    max_remainder_vars::Union{Nothing, Integer} = nothing,
    redundancy::AbstractString = "mmi",
    k_max::Integer = 12,
    k_min::Integer = 2,
    alpha::Real = 0.5,
    loss_tol::Real = 0.05,
    max_iter::Integer = 40,
    max_cardinality::Union{Nothing, Integer} = 5,
)
    db, nv, ns = _to_rm2_i64(data)
    rv, rp, rl = _idx0_opt(remainder_idxs)
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve rv begin
        _check(
            ccall(
                _sym(:nthwise_epid_pair),
                Int32,
                (Ptr{Int64}, Csize_t, Csize_t, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Bool, Csize_t, Cstring, Csize_t, Csize_t, Float64, Float64, Csize_t, Bool, Csize_t, Ref{Ptr{Cvoid}}),
                db, nv, ns, Csize_t(source_idx - 1), Csize_t(target_idx - 1),
                rp, rl, max_remainder_vars !== nothing,
                max_remainder_vars === nothing ? Csize_t(0) : Csize_t(max_remainder_vars),
                String(redundancy), Csize_t(k_max), Csize_t(k_min), Float64(alpha), Float64(loss_tol), Csize_t(max_iter),
                max_cardinality !== nothing, max_cardinality === nothing ? Csize_t(0) : Csize_t(max_cardinality), ref,
            ),
        )
    end
    ptr = ref[]
    try
        sum_ref = Ref{CEpidPairSummary}()
        _check(ccall(_sym(:nthwise_epid_pair_result_summary), Int32, (Ptr{Cvoid}, Ref{CEpidPairSummary}), ptr, sum_ref))
        sm = sum_ref[]
        emb = Vector{Int64}(undef, Int(sm.n_samples))
        _check(ccall(_sym(:nthwise_epid_pair_result_copy_embedding), Int32, (Ptr{Cvoid}, Ptr{Int64}), ptr, emb))
        return (
            source_idx = Int(sm.source_idx) + 1,
            target_idx = Int(sm.target_idx) + 1,
            redundant = sm.redundant,
            unique_source = sm.unique_source,
            unique_remainder = sm.unique_remainder,
            synergistic = sm.synergistic,
            total_mi = sm.total_mi,
            target_entropy = sm.target_entropy,
            shares = (
                redundant = sm.share_redundant,
                unique_source = sm.share_unique_source,
                unique_remainder = sm.share_unique_remainder,
                synergistic = sm.share_synergistic,
            ),
            cmi = sm.cmi,
            ncmi = sm.ncmi,
            cmi_embedded = sm.cmi_embedded,
            relative_cmi_loss = sm.relative_cmi_loss,
            k_realized = Int(sm.k_realized),
            embedding = emb,
        )
    finally
        ccall(_sym(:nthwise_epid_pair_result_free), Cvoid, (Ptr{Cvoid},), ptr)
    end
end

function epid_network(
    data::AbstractMatrix{<:Integer};
    max_remainder_vars::Union{Nothing, Integer} = nothing,
    redundancy::AbstractString = "mmi",
    k_max::Integer = 12,
    k_min::Integer = 2,
    alpha::Real = 0.5,
    loss_tol::Real = 0.05,
    max_iter::Integer = 40,
    max_cardinality::Union{Nothing, Integer} = 5,
)
    db, nv, ns = _to_rm2_i64(data)
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    _check(
        ccall(
            _sym(:nthwise_epid_network),
            Int32,
            (Ptr{Int64}, Csize_t, Csize_t, Bool, Csize_t, Cstring, Csize_t, Csize_t, Float64, Float64, Csize_t, Bool, Csize_t, Ref{Ptr{Cvoid}}),
            db, nv, ns, max_remainder_vars !== nothing,
            max_remainder_vars === nothing ? Csize_t(0) : Csize_t(max_remainder_vars),
            String(redundancy), Csize_t(k_max), Csize_t(k_min), Float64(alpha), Float64(loss_tol), Csize_t(max_iter),
            max_cardinality !== nothing, max_cardinality === nothing ? Csize_t(0) : Csize_t(max_cardinality), ref,
        ),
    )
    ptr = ref[]
    try
        p = Int(ccall(_sym(:nthwise_epid_network_result_n_vars), Csize_t, (Ptr{Cvoid},), ptr))
        n2 = p * p
        red = Vector{Float64}(undef, n2)
        us = Vector{Float64}(undef, n2)
        ur = Vector{Float64}(undef, n2)
        syn = Vector{Float64}(undef, n2)
        tmi = Vector{Float64}(undef, n2)
        sred = Vector{Float64}(undef, n2)
        sus = Vector{Float64}(undef, n2)
        sur = Vector{Float64}(undef, n2)
        ssyn = Vector{Float64}(undef, n2)
        cmi = Vector{Float64}(undef, n2)
        ncmi = Vector{Float64}(undef, n2)
        krel = Vector{Int64}(undef, n2)
        _check(
            ccall(
                _sym(:nthwise_epid_network_result_copy),
                Int32,
                (Ptr{Cvoid}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Int64}),
                ptr, red, us, ur, syn, tmi, sred, sus, sur, ssyn, cmi, ncmi, krel,
            ),
        )
        return (
            redundant = _from_rm2(red, p, p),
            unique_source = _from_rm2(us, p, p),
            unique_remainder = _from_rm2(ur, p, p),
            synergistic = _from_rm2(syn, p, p),
            total_mi = _from_rm2(tmi, p, p),
            share_redundant = _from_rm2(sred, p, p),
            share_unique_source = _from_rm2(sus, p, p),
            share_unique_remainder = _from_rm2(sur, p, p),
            share_synergistic = _from_rm2(ssyn, p, p),
            cmi = _from_rm2(cmi, p, p),
            ncmi = _from_rm2(ncmi, p, p),
            k_realized = _from_rm2(krel, p, p),
        )
    finally
        ccall(_sym(:nthwise_epid_network_result_free), Cvoid, (Ptr{Cvoid},), ptr)
    end
end

function amalgamate_multivariate_pid(pid_atoms::AbstractDict, focal_idx::Integer)
    focal_idx >= 1 || throw(ArgumentError("Julia focal_idx must be >= 1, got $focal_idx"))
    labels = String[]
    vals = Float64[]
    for (atom, v) in pid_atoms
        push!(labels, _format_atom_label(atom))
        push!(vals, Float64(v))
    end
    out = Ref{CAmalgamatedPid}()
    _check(
        ccall(
            _sym(:nthwise_epid_amalgamate_pid_from_labels),
            Int32,
            (Ptr{Cstring}, Ptr{Float64}, Csize_t, Csize_t, Ref{CAmalgamatedPid}),
            labels,
            vals,
            Csize_t(length(vals)),
            Csize_t(focal_idx - 1),
            out,
        ),
    )
    r = out[]
    return (
        unique_source = r.unique_source,
        unique_remainder = r.unique_remainder,
        redundant = r.redundant,
        synergistic = r.synergistic,
    )
end

export acib_embedding, cap_cardinality, epid_pair, epid_network, amalgamate_multivariate_pid

end # module EPID
