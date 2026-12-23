//! C99 FFI bindings for `nthwise::epid`.

use crate::types::{
    DecompAtoms, nthwise_acib_result_t, nthwise_amalgamated_pid_t, nthwise_decomp_result_t,
    nthwise_epid_network_result_t, nthwise_epid_pair_result_t, parse_single_atom_label,
};
use crate::{
    array2_from_ptr, copy_to_out, cstr_to_str, err_arg, err_comp, err_null, ffi_try,
    nthwise_status_t, opt_slice_from_ptr, slice_from_ptr,
};
use nthwise::epid;
use std::collections::HashMap;
use std::ffi::c_char;

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_epid_acib_embedding(
    source: *const i64,
    target: *const i64,
    remainder: *const i64,
    n_rem: usize,
    n_samples: usize,
    k_max: usize,
    k_min: usize,
    alpha: f64,
    loss_tol: f64,
    max_iter: usize,
    out_res: *mut *mut nthwise_acib_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let s = unsafe { slice_from_ptr(source, n_samples, "source")? };
        let t = unsafe { slice_from_ptr(target, n_samples, "target")? };
        let rem = unsafe { array2_from_ptr(remainder, n_rem, n_samples, "remainder")? };
        let res = epid::acib_embedding(s, t, &rem, k_max, k_min, alpha, loss_tol, max_iter)
            .map_err(err_comp)?;
        unsafe { *out_res = Box::into_raw(Box::new(nthwise_acib_result_t { inner: res })) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_epid_cap_cardinality(
    vals: *const i64,
    len: usize,
    max_card: usize,
    out_capped: *mut i64,
) -> nthwise_status_t {
    ffi_try(|| {
        let v = unsafe { slice_from_ptr(vals, len, "vals")? };
        let capped = epid::cap_cardinality(v, max_card);
        unsafe { copy_to_out(out_capped, &capped, "out_capped") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_epid_pair(
    data: *const i64,
    n_vars: usize,
    n_samples: usize,
    source_idx: usize,
    target_idx: usize,
    remainder_idxs: *const usize,
    n_remainder: usize,
    has_max_remainder_vars: bool,
    max_remainder_vars: usize,
    redundancy: *const c_char,
    k_max: usize,
    k_min: usize,
    alpha: f64,
    loss_tol: f64,
    max_iter: usize,
    has_max_cardinality: bool,
    max_cardinality: usize,
    out_res: *mut *mut nthwise_epid_pair_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let rem = unsafe { opt_slice_from_ptr(remainder_idxs, n_remainder) };
        let max_rem = if has_max_remainder_vars {
            Some(max_remainder_vars)
        } else {
            None
        };
        let red = unsafe { cstr_to_str(redundancy, "redundancy")? };
        let max_card = if has_max_cardinality {
            Some(max_cardinality)
        } else {
            None
        };
        let res = epid::epid_pair(
            &d,
            source_idx,
            target_idx,
            rem,
            max_rem,
            red,
            k_max,
            k_min,
            alpha,
            loss_tol,
            max_iter,
            max_card,
        )
        .map_err(err_comp)?;
        unsafe { *out_res = Box::into_raw(Box::new(nthwise_epid_pair_result_t { inner: res })) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_epid_network(
    data: *const i64,
    n_vars: usize,
    n_samples: usize,
    has_max_remainder_vars: bool,
    max_remainder_vars: usize,
    redundancy: *const c_char,
    k_max: usize,
    k_min: usize,
    alpha: f64,
    loss_tol: f64,
    max_iter: usize,
    has_max_cardinality: bool,
    max_cardinality: usize,
    out_res: *mut *mut nthwise_epid_network_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let max_rem = if has_max_remainder_vars {
            Some(max_remainder_vars)
        } else {
            None
        };
        let red = unsafe { cstr_to_str(redundancy, "redundancy")? };
        let max_card = if has_max_cardinality {
            Some(max_cardinality)
        } else {
            None
        };
        let res = epid::epid_network(
            &d, max_rem, red, k_max, k_min, alpha, loss_tol, max_iter, max_card,
        )
        .map_err(err_comp)?;
        unsafe {
            *out_res = Box::into_raw(Box::new(nthwise_epid_network_result_t { inner: res }));
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_epid_amalgamate_pid(
    decomp: *const nthwise_decomp_result_t,
    focal_idx: usize,
    out_res: *mut nthwise_amalgamated_pid_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if decomp.is_null() {
            return Err(err_null("decomp"));
        }
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let map: HashMap<Vec<Vec<usize>>, f64> = match unsafe { &(*decomp).atoms } {
            DecompAtoms::Single(atoms) => atoms
                .iter()
                .cloned()
                .zip(unsafe { (*decomp).avg.iter().copied() })
                .collect(),
            DecompAtoms::Product(_) => {
                return Err(err_arg(
                    "amalgamate_pid requires a single-target PID decomposition",
                ));
            }
        };
        let (unq_s, unq_r, red, syn) = epid::amalgamate_multivariate_pid(&map, focal_idx);
        unsafe {
            *out_res = nthwise_amalgamated_pid_t {
                unique_source: unq_s,
                unique_remainder: unq_r,
                redundant: red,
                synergistic: syn,
            };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_epid_amalgamate_pid_from_labels(
    atom_labels: *const *const c_char,
    values: *const f64,
    n_atoms: usize,
    focal_idx: usize,
    out_res: *mut nthwise_amalgamated_pid_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let labels = unsafe { slice_from_ptr(atom_labels, n_atoms, "atom_labels")? };
        let vals = unsafe { slice_from_ptr(values, n_atoms, "values")? };
        let mut map: HashMap<Vec<Vec<usize>>, f64> = HashMap::with_capacity(n_atoms);
        for (&lbl_ptr, &v) in labels.iter().zip(vals.iter()) {
            let lbl = unsafe { cstr_to_str(lbl_ptr, "atom_labels[i]")? };
            let atom = parse_single_atom_label(lbl)?;
            map.insert(atom, v);
        }
        let (unq_s, unq_r, red, syn) = epid::amalgamate_multivariate_pid(&map, focal_idx);
        unsafe {
            *out_res = nthwise_amalgamated_pid_t {
                unique_source: unq_s,
                unique_remainder: unq_r,
                redundant: red,
                synergistic: syn,
            };
        }
        Ok(())
    })
}
