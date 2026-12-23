module Lattices

using ..Nthwise: _sym, _check, _to_rm2_f64, _from_rm2, _mark_handle_created!

mutable struct Lattice
    ptr::Ptr{Cvoid}
    function Lattice(ptr::Ptr{Cvoid})
        _mark_handle_created!()
        l = new(ptr)
        finalizer(l) do obj
            if obj.ptr != C_NULL
                ccall(_sym(:nthwise_lattice_free), Cvoid, (Ptr{Cvoid},), obj.ptr)
                obj.ptr = C_NULL
            end
        end
        return l
    end
end

Base.length(l::Lattice) = Int(ccall(_sym(:nthwise_lattice_len), Csize_t, (Ptr{Cvoid},), l.ptr))
is_product(l::Lattice) = ccall(_sym(:nthwise_lattice_is_product), Bool, (Ptr{Cvoid},), l.ptr)
top_idx(l::Lattice) = Int(ccall(_sym(:nthwise_lattice_top_idx), Csize_t, (Ptr{Cvoid},), l.ptr)) + 1
bottom_idx(l::Lattice) = Int(ccall(_sym(:nthwise_lattice_bottom_idx), Csize_t, (Ptr{Cvoid},), l.ptr)) + 1

function build_single_lattice(num_inputs::Integer)::Lattice
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    _check(ccall(_sym(:nthwise_lattice_single), Int32, (Csize_t, Ref{Ptr{Cvoid}}), Csize_t(num_inputs), ref))
    return Lattice(ref[])
end

function build_product_lattice(num_inputs::Integer, num_target::Integer)::Lattice
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    _check(
        ccall(
            _sym(:nthwise_lattice_product),
            Int32,
            (Csize_t, Csize_t, Ref{Ptr{Cvoid}}),
            Csize_t(num_inputs),
            Csize_t(num_target),
            ref,
        ),
    )
    return Lattice(ref[])
end

function atom_label(l::Lattice, node_idx::Integer)::String
    idx0 = Csize_t(node_idx - 1)
    n = Int(ccall(_sym(:nthwise_lattice_atom_label), Csize_t, (Ptr{Cvoid}, Csize_t, Ptr{UInt8}, Csize_t), l.ptr, idx0, C_NULL, 0))
    buf = Vector{UInt8}(undef, n + 1)
    ccall(_sym(:nthwise_lattice_atom_label), Csize_t, (Ptr{Cvoid}, Csize_t, Ptr{UInt8}, Csize_t), l.ptr, idx0, buf, Csize_t(length(buf)))
    return String(buf[1:n])
end

function distances_from_top(l::Lattice)::Vector{Int}
    n = length(l)
    buf = Vector{Csize_t}(undef, n)
    _check(ccall(_sym(:nthwise_lattice_copy_distances), Int32, (Ptr{Cvoid}, Ptr{Csize_t}), l.ptr, buf))
    return Int.(buf)
end

function children(l::Lattice, node_idx::Integer)::Vector{Int}
    idx0 = Csize_t(node_idx - 1)
    n = Int(ccall(_sym(:nthwise_lattice_n_children), Csize_t, (Ptr{Cvoid}, Csize_t), l.ptr, idx0))
    buf = Vector{Csize_t}(undef, n)
    _check(ccall(_sym(:nthwise_lattice_copy_children), Int32, (Ptr{Cvoid}, Csize_t, Ptr{Csize_t}), l.ptr, idx0, buf))
    return Int.(buf) .+ 1
end

function descendants(l::Lattice, node_idx::Integer)::Vector{Int}
    idx0 = Csize_t(node_idx - 1)
    n = Int(ccall(_sym(:nthwise_lattice_n_descendants), Csize_t, (Ptr{Cvoid}, Csize_t), l.ptr, idx0))
    buf = Vector{Csize_t}(undef, n)
    _check(ccall(_sym(:nthwise_lattice_copy_descendants), Int32, (Ptr{Cvoid}, Csize_t, Ptr{Csize_t}), l.ptr, idx0, buf))
    return Int.(buf) .+ 1
end

function mobius_inversion(l::Lattice, total_info::AbstractVector{<:Real})::Vector{Float64}
    vals = Float64.(collect(total_info))
    out = Vector{Float64}(undef, length(vals))
    _check(
        ccall(
            _sym(:nthwise_lattice_mobius_scalar),
            Int32,
            (Ptr{Cvoid}, Ptr{Float64}, Csize_t, Ptr{Float64}),
            l.ptr,
            vals,
            Csize_t(length(vals)),
            out,
        ),
    )
    return out
end

function mobius_inversion(l::Lattice, total_info::AbstractMatrix{<:Real})::Matrix{Float64}
    buf, nn, ns = _to_rm2_f64(total_info)
    out = Vector{Float64}(undef, Int(nn * ns))
    _check(
        ccall(
            _sym(:nthwise_lattice_mobius_vec),
            Int32,
            (Ptr{Cvoid}, Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}),
            l.ptr,
            buf,
            nn,
            ns,
            out,
        ),
    )
    return _from_rm2(out, nn, ns)
end

const load_lattice = build_single_lattice
const construct_product_lattice = build_product_lattice

export Lattice,
    build_single_lattice,
    build_product_lattice,
    load_lattice,
    construct_product_lattice,
    is_product,
    top_idx,
    bottom_idx,
    atom_label,
    distances_from_top,
    children,
    descendants,
    mobius_inversion

end # module Lattices
