//! C99 FFI bindings for `nthwise::lattices`.

use crate::types::{
    LatticeKind, format_atom, format_product_atom, nthwise_lattice_t, write_cstr_buf,
};
use crate::{copy_to_out, err_arg, err_null, ffi_try, nthwise_status_t, slice_from_ptr};
use nthwise::lattices;
use std::ffi::c_char;

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_lattice_single(
    num_inputs: usize,
    out_lattice: *mut *mut nthwise_lattice_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_lattice.is_null() {
            return Err(err_null("out_lattice"));
        }
        let lat = lattices::build_single_lattice(num_inputs).map_err(err_arg)?;
        let boxed = Box::new(nthwise_lattice_t {
            kind: LatticeKind::Single(lat),
        });
        unsafe { *out_lattice = Box::into_raw(boxed) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_lattice_product(
    num_inputs: usize,
    num_target: usize,
    out_lattice: *mut *mut nthwise_lattice_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_lattice.is_null() {
            return Err(err_null("out_lattice"));
        }
        let l1 = lattices::build_single_lattice(num_inputs).map_err(err_arg)?;
        let l2 = lattices::build_single_lattice(num_target).map_err(err_arg)?;
        let prod = lattices::build_product_lattice(&l1, &l2);
        let boxed = Box::new(nthwise_lattice_t {
            kind: LatticeKind::Product(prod),
        });
        unsafe { *out_lattice = Box::into_raw(boxed) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_lattice_free(lattice: *mut nthwise_lattice_t) {
    if !lattice.is_null() {
        unsafe { drop(Box::from_raw(lattice)) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_lattice_len(lattice: *const nthwise_lattice_t) -> usize {
    if lattice.is_null() {
        return 0;
    }
    match unsafe { &(*lattice).kind } {
        LatticeKind::Single(l) => l.atoms.len(),
        LatticeKind::Product(l) => l.atoms.len(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_lattice_is_product(lattice: *const nthwise_lattice_t) -> bool {
    if lattice.is_null() {
        return false;
    }
    matches!(unsafe { &(*lattice).kind }, LatticeKind::Product(_))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_lattice_top_idx(lattice: *const nthwise_lattice_t) -> usize {
    if lattice.is_null() {
        return 0;
    }
    match unsafe { &(*lattice).kind } {
        LatticeKind::Single(l) => l.top_idx,
        LatticeKind::Product(l) => l.top_idx,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_lattice_bottom_idx(lattice: *const nthwise_lattice_t) -> usize {
    if lattice.is_null() {
        return 0;
    }
    match unsafe { &(*lattice).kind } {
        LatticeKind::Single(l) => l.bottom_idx,
        LatticeKind::Product(l) => l.bottom_idx,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_lattice_copy_distances(
    lattice: *const nthwise_lattice_t,
    out_distances: *mut usize,
) -> nthwise_status_t {
    ffi_try(|| {
        if lattice.is_null() {
            return Err(err_null("lattice"));
        }
        let d = match unsafe { &(*lattice).kind } {
            LatticeKind::Single(l) => &l.distance_from_top,
            LatticeKind::Product(l) => &l.distance_from_top,
        };
        unsafe { copy_to_out(out_distances, d, "out_distances") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_lattice_atom_label(
    lattice: *const nthwise_lattice_t,
    node_idx: usize,
    buf: *mut c_char,
    buf_len: usize,
) -> usize {
    if lattice.is_null() {
        return 0;
    }
    let label = match unsafe { &(*lattice).kind } {
        LatticeKind::Single(l) => match l.atoms.get(node_idx) {
            Some(a) => format_atom(a),
            None => return 0,
        },
        LatticeKind::Product(l) => match l.atoms.get(node_idx) {
            Some(pa) => format_product_atom(pa),
            None => return 0,
        },
    };
    unsafe { write_cstr_buf(&label, buf, buf_len) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_lattice_n_children(
    lattice: *const nthwise_lattice_t,
    node_idx: usize,
) -> usize {
    if lattice.is_null() {
        return 0;
    }
    match unsafe { &(*lattice).kind } {
        LatticeKind::Single(l) => l.children.get(node_idx).map_or(0, Vec::len),
        LatticeKind::Product(l) => l.children.get(node_idx).map_or(0, Vec::len),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_lattice_copy_children(
    lattice: *const nthwise_lattice_t,
    node_idx: usize,
    out_children: *mut usize,
) -> nthwise_status_t {
    ffi_try(|| {
        if lattice.is_null() {
            return Err(err_null("lattice"));
        }
        let ch = match unsafe { &(*lattice).kind } {
            LatticeKind::Single(l) => l.children.get(node_idx),
            LatticeKind::Product(l) => l.children.get(node_idx),
        }
        .ok_or_else(|| err_arg("node_idx out of range"))?;
        unsafe { copy_to_out(out_children, ch, "out_children") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_lattice_n_descendants(
    lattice: *const nthwise_lattice_t,
    node_idx: usize,
) -> usize {
    if lattice.is_null() {
        return 0;
    }
    match unsafe { &(*lattice).kind } {
        LatticeKind::Single(l) => l.descendants.get(node_idx).map_or(0, Vec::len),
        LatticeKind::Product(l) => l.descendants.get(node_idx).map_or(0, Vec::len),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_lattice_copy_descendants(
    lattice: *const nthwise_lattice_t,
    node_idx: usize,
    out_descendants: *mut usize,
) -> nthwise_status_t {
    ffi_try(|| {
        if lattice.is_null() {
            return Err(err_null("lattice"));
        }
        let desc = match unsafe { &(*lattice).kind } {
            LatticeKind::Single(l) => l.descendants.get(node_idx),
            LatticeKind::Product(l) => l.descendants.get(node_idx),
        }
        .ok_or_else(|| err_arg("node_idx out of range"))?;
        unsafe { copy_to_out(out_descendants, desc, "out_descendants") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_lattice_mobius_scalar(
    lattice: *const nthwise_lattice_t,
    total_info: *const f64,
    len: usize,
    out_pi: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if lattice.is_null() {
            return Err(err_null("lattice"));
        }
        let n = unsafe { nthwise_lattice_len(lattice) };
        if len != n {
            return Err(err_arg(format!(
                "Expected total_info length {n}, got {len}"
            )));
        }
        let vals = unsafe { slice_from_ptr(total_info, len, "total_info")? };
        let pi = match unsafe { &(*lattice).kind } {
            LatticeKind::Single(l) => lattices::mobius_inversion_scalar(l, vals),
            LatticeKind::Product(l) => lattices::mobius_inversion_scalar(l, vals),
        };
        unsafe { copy_to_out(out_pi, &pi, "out_pi") }
    })
}

/// Vectorized Möbius inversion: `total_info` is `(n_nodes, n_samples)` row-major.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_lattice_mobius_vec(
    lattice: *const nthwise_lattice_t,
    total_info: *const f64,
    n_nodes: usize,
    n_samples: usize,
    out_pi: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if lattice.is_null() {
            return Err(err_null("lattice"));
        }
        let n = unsafe { nthwise_lattice_len(lattice) };
        if n_nodes != n {
            return Err(err_arg(format!(
                "Expected n_nodes {n}, got {n_nodes}"
            )));
        }
        let total = n_nodes
            .checked_mul(n_samples)
            .ok_or_else(|| err_arg("Shape overflow"))?;
        let flat = unsafe { slice_from_ptr(total_info, total, "total_info")? };
        let rows: Vec<Vec<f64>> = (0..n_nodes)
            .map(|i| flat[i * n_samples..(i + 1) * n_samples].to_vec())
            .collect();
        let pi = match unsafe { &(*lattice).kind } {
            LatticeKind::Single(l) => lattices::mobius_inversion_vec(l, &rows),
            LatticeKind::Product(l) => lattices::mobius_inversion_vec(l, &rows),
        };
        let mut out_flat = Vec::with_capacity(total);
        for row in pi {
            out_flat.extend_from_slice(&row);
        }
        unsafe { copy_to_out(out_pi, &out_flat, "out_pi") }
    })
}
