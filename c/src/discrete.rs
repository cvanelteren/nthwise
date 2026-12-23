//! C99 FFI bindings for `nthwise::discrete`.

use crate::types::{
    nthwise_decomp_result_t, nthwise_discrete_dist_t, nthwise_idep_result_t,
};
use crate::{
    array2_from_ptr, check_indices, check_subset_size, copy_to_out, cstr_to_str, err_arg, err_comp,
    err_null, ffi_try, nthwise_status_t, slice_from_ptr,
};
use nthwise::discrete::{self, DirichletPrior, DiscreteDist, State};
use std::ffi::c_char;

// =========================================================================
// DiscreteDist lifecycle & constructors
// =========================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_dist_new(
    n_states: usize,
    n_vars: usize,
    states_rowmajor: *const i64,
    probs: *const f64,
    out_dist: *mut *mut nthwise_discrete_dist_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_dist.is_null() {
            return Err(err_null("out_dist"));
        }
        let total = n_states
            .checked_mul(n_vars)
            .ok_or_else(|| err_arg("Shape overflow for states"))?;
        let s_slice = unsafe { slice_from_ptr(states_rowmajor, total, "states_rowmajor")? };
        let p_slice = unsafe { slice_from_ptr(probs, n_states, "probs")? };
        if p_slice.iter().any(|p| !p.is_finite() || *p < 0.0) {
            return Err(err_arg("Probabilities must be finite and non-negative"));
        }
        let mut pairs: Vec<(State, f64)> = Vec::with_capacity(n_states);
        for i in 0..n_states {
            let st = s_slice[i * n_vars..(i + 1) * n_vars].to_vec();
            pairs.push((st, p_slice[i]));
        }
        let dist = DiscreteDist::from_pairs(pairs);
        unsafe {
            *out_dist = Box::into_raw(Box::new(nthwise_discrete_dist_t { inner: dist }));
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_dist_free(dist: *mut nthwise_discrete_dist_t) {
    if !dist.is_null() {
        unsafe { drop(Box::from_raw(dist)) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_dist_n_states(
    dist: *const nthwise_discrete_dist_t,
) -> usize {
    if dist.is_null() {
        return 0;
    }
    unsafe { (*dist).inner.states.len() }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_dist_n_vars(
    dist: *const nthwise_discrete_dist_t,
) -> usize {
    if dist.is_null() {
        return 0;
    }
    unsafe { (*dist).inner.n_vars }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_dist_copy(
    dist: *const nthwise_discrete_dist_t,
    out_states_rowmajor: *mut i64,
    out_probs: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if dist.is_null() {
            return Err(err_null("dist"));
        }
        let d = unsafe { &(*dist).inner };
        if !out_states_rowmajor.is_null() {
            let mut flat = Vec::with_capacity(d.states.len() * d.n_vars);
            for st in &d.states {
                flat.extend_from_slice(st);
            }
            unsafe { copy_to_out(out_states_rowmajor, &flat, "out_states_rowmajor")? };
        }
        if !out_probs.is_null() {
            unsafe { copy_to_out(out_probs, &d.probs, "out_probs")? };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_construct_joint_dist(
    data: *const i64,
    n_vars: usize,
    n_samples: usize,
    out_dist: *mut *mut nthwise_discrete_dist_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_dist.is_null() {
            return Err(err_null("out_dist"));
        }
        let arr = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let dist = discrete::construct_joint_distribution(&arr);
        unsafe {
            *out_dist = Box::into_raw(Box::new(nthwise_discrete_dist_t { inner: dist }));
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_generate_closed_dist(
    n: usize,
    seed: u64,
    out_dist: *mut *mut nthwise_discrete_dist_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_dist.is_null() {
            return Err(err_null("out_dist"));
        }
        let dist = discrete::try_generate_closed_distribution(n, seed).map_err(err_arg)?;
        unsafe {
            *out_dist = Box::into_raw(Box::new(nthwise_discrete_dist_t { inner: dist }));
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_marginal_dist(
    dist: *const nthwise_discrete_dist_t,
    idxs: *const usize,
    n_idxs: usize,
    out_dist: *mut *mut nthwise_discrete_dist_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if dist.is_null() {
            return Err(err_null("dist"));
        }
        if out_dist.is_null() {
            return Err(err_null("out_dist"));
        }
        let d = unsafe { &(*dist).inner };
        let id = unsafe { slice_from_ptr(idxs, n_idxs, "idxs")? };
        check_indices(d.n_vars, &[id]).map_err(err_arg)?;
        let marg = discrete::get_marginal_distribution(id, d);
        unsafe {
            *out_dist = Box::into_raw(Box::new(nthwise_discrete_dist_t { inner: marg }));
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_dirichlet_probs(
    data: *const i64,
    n_vars: usize,
    n_samples: usize,
    prior_name: *const c_char,
    prior_custom: *const f64,
    prior_custom_len: usize,
    alphabet_rowmajor: *const i64,
    alphabet_len: usize,
    out_dist: *mut *mut nthwise_discrete_dist_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_dist.is_null() {
            return Err(err_null("out_dist"));
        }
        let arr = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let custom_slice;
        let prior = if !prior_name.is_null() {
            let name = unsafe { cstr_to_str(prior_name, "prior_name")? };
            DirichletPrior::Named(name)
        } else if !prior_custom.is_null() {
            custom_slice = unsafe { slice_from_ptr(prior_custom, prior_custom_len, "prior_custom")? };
            DirichletPrior::Custom(custom_slice)
        } else {
            return Err(err_arg(
                "Must provide either prior_name or prior_custom",
            ));
        };
        let alpha_vec: Option<Vec<State>> = if !alphabet_rowmajor.is_null() {
            let total = alphabet_len
                .checked_mul(n_vars)
                .ok_or_else(|| err_arg("Alphabet shape overflow"))?;
            let flat = unsafe { slice_from_ptr(alphabet_rowmajor, total, "alphabet_rowmajor")? };
            Some(
                (0..alphabet_len)
                    .map(|i| flat[i * n_vars..(i + 1) * n_vars].to_vec())
                    .collect(),
            )
        } else {
            None
        };
        let dist = discrete::dirichlet_probabilities(&arr, prior, alpha_vec.as_deref())
            .map_err(err_comp)?;
        unsafe {
            *out_dist = Box::into_raw(Box::new(nthwise_discrete_dist_t { inner: dist }));
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_maxent_dist(
    dist: *const nthwise_discrete_dist_t,
    constraints_flat: *const usize,
    constraint_lens: *const usize,
    n_constraints: usize,
    has_order: bool,
    order: usize,
    max_iters: usize,
    tol: f64,
    out_dist: *mut *mut nthwise_discrete_dist_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if dist.is_null() {
            return Err(err_null("dist"));
        }
        if out_dist.is_null() {
            return Err(err_null("out_dist"));
        }
        let d = unsafe { &(*dist).inner };
        let constraints: Option<Vec<Vec<usize>>> = if !constraint_lens.is_null() && n_constraints > 0 {
            let lens = unsafe { slice_from_ptr(constraint_lens, n_constraints, "constraint_lens")? };
            let total: usize = lens.iter().sum();
            let flat = unsafe { slice_from_ptr(constraints_flat, total, "constraints_flat")? };
            let mut groups = Vec::with_capacity(n_constraints);
            let mut offset = 0;
            for &l in lens {
                groups.push(flat[offset..offset + l].to_vec());
                offset += l;
            }
            Some(groups)
        } else {
            None
        };
        let ord = if has_order { Some(order) } else { None };
        let me = discrete::constrained_maximum_entropy_distributions(
            d,
            constraints.as_deref(),
            ord,
            max_iters,
            tol,
        )
        .map_err(err_comp)?;
        unsafe {
            *out_dist = Box::into_raw(Box::new(nthwise_discrete_dist_t { inner: me }));
        }
        Ok(())
    })
}

// =========================================================================
// Shannon & Multivariate MI (avg + optional per-state local matching dist order)
// =========================================================================

fn fill_local_by_dist(
    dist: &DiscreteDist,
    ptw: &rustc_hash::FxHashMap<State, f64>,
    out_local: *mut f64,
) -> Result<(), (nthwise_status_t, String)> {
    if !out_local.is_null() {
        let vals: Vec<f64> = dist
            .states
            .iter()
            .map(|s| ptw.get(s).copied().unwrap_or(0.0))
            .collect();
        unsafe { copy_to_out(out_local, &vals, "out_local")? };
    }
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_shannon_entropy(
    dist: *const nthwise_discrete_dist_t,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if dist.is_null() {
            return Err(err_null("dist"));
        }
        if out_avg.is_null() {
            return Err(err_null("out_avg"));
        }
        let d = unsafe { &(*dist).inner };
        let (ptw, avg) = discrete::shannon_entropy(d);
        unsafe { *out_avg = avg };
        fill_local_by_dist(d, &ptw, out_local)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_conditional_entropy(
    dist: *const nthwise_discrete_dist_t,
    idxs_x: *const usize,
    n_x: usize,
    idxs_y: *const usize,
    n_y: usize,
    out_avg: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if dist.is_null() {
            return Err(err_null("dist"));
        }
        if out_avg.is_null() {
            return Err(err_null("out_avg"));
        }
        let d = unsafe { &(*dist).inner };
        let ix = unsafe { slice_from_ptr(idxs_x, n_x, "idxs_x")? };
        let iy = unsafe { slice_from_ptr(idxs_y, n_y, "idxs_y")? };
        check_indices(d.n_vars, &[ix, iy]).map_err(err_arg)?;
        let (_, avg) = discrete::conditional_entropy(ix, iy, d);
        unsafe { *out_avg = avg };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_mutual_information(
    dist: *const nthwise_discrete_dist_t,
    idxs_x: *const usize,
    n_x: usize,
    idxs_y: *const usize,
    n_y: usize,
    out_avg: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if dist.is_null() {
            return Err(err_null("dist"));
        }
        if out_avg.is_null() {
            return Err(err_null("out_avg"));
        }
        let d = unsafe { &(*dist).inner };
        let ix = unsafe { slice_from_ptr(idxs_x, n_x, "idxs_x")? };
        let iy = unsafe { slice_from_ptr(idxs_y, n_y, "idxs_y")? };
        check_indices(d.n_vars, &[ix, iy]).map_err(err_arg)?;
        let (_, avg) = discrete::mutual_information(ix, iy, d);
        unsafe { *out_avg = avg };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_conditional_mutual_information(
    dist: *const nthwise_discrete_dist_t,
    idxs_x: *const usize,
    n_x: usize,
    idxs_y: *const usize,
    n_y: usize,
    idxs_z: *const usize,
    n_z: usize,
    out_avg: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if dist.is_null() {
            return Err(err_null("dist"));
        }
        if out_avg.is_null() {
            return Err(err_null("out_avg"));
        }
        let d = unsafe { &(*dist).inner };
        let ix = unsafe { slice_from_ptr(idxs_x, n_x, "idxs_x")? };
        let iy = unsafe { slice_from_ptr(idxs_y, n_y, "idxs_y")? };
        let iz = unsafe { slice_from_ptr(idxs_z, n_z, "idxs_z")? };
        check_indices(d.n_vars, &[ix, iy, iz]).map_err(err_arg)?;
        let (_, avg) = discrete::conditional_mutual_information(ix, iy, iz, d);
        unsafe { *out_avg = avg };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_kl_divergence(
    post: *const nthwise_discrete_dist_t,
    prior: *const nthwise_discrete_dist_t,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if post.is_null() {
            return Err(err_null("post"));
        }
        if prior.is_null() {
            return Err(err_null("prior"));
        }
        if out_avg.is_null() {
            return Err(err_null("out_avg"));
        }
        let p = unsafe { &(*post).inner };
        let q = unsafe { &(*prior).inner };
        let (ptw, avg) = discrete::kullback_leibler_divergence(p, q).map_err(err_comp)?;
        unsafe { *out_avg = avg };
        fill_local_by_dist(p, &ptw, out_local)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_total_correlation(
    dist: *const nthwise_discrete_dist_t,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if dist.is_null() {
            return Err(err_null("dist"));
        }
        if out_avg.is_null() {
            return Err(err_null("out_avg"));
        }
        let d = unsafe { &(*dist).inner };
        let (ptw, avg) = discrete::total_correlation(d);
        unsafe { *out_avg = avg };
        fill_local_by_dist(d, &ptw, out_local)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_delta_k(
    dist: *const nthwise_discrete_dist_t,
    k: i64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if dist.is_null() {
            return Err(err_null("dist"));
        }
        if out_avg.is_null() {
            return Err(err_null("out_avg"));
        }
        let d = unsafe { &(*dist).inner };
        let (ptw, avg) = discrete::delta_k(k, d);
        unsafe { *out_avg = avg };
        fill_local_by_dist(d, &ptw, out_local)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_s_information(
    dist: *const nthwise_discrete_dist_t,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if dist.is_null() {
            return Err(err_null("dist"));
        }
        if out_avg.is_null() {
            return Err(err_null("out_avg"));
        }
        let d = unsafe { &(*dist).inner };
        let (ptw, avg) = discrete::s_information(d);
        unsafe { *out_avg = avg };
        fill_local_by_dist(d, &ptw, out_local)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_dual_total_correlation(
    dist: *const nthwise_discrete_dist_t,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if dist.is_null() {
            return Err(err_null("dist"));
        }
        if out_avg.is_null() {
            return Err(err_null("out_avg"));
        }
        let d = unsafe { &(*dist).inner };
        let (ptw, avg) = discrete::dual_total_correlation(d);
        unsafe { *out_avg = avg };
        fill_local_by_dist(d, &ptw, out_local)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_o_information(
    dist: *const nthwise_discrete_dist_t,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if dist.is_null() {
            return Err(err_null("dist"));
        }
        if out_avg.is_null() {
            return Err(err_null("out_avg"));
        }
        let d = unsafe { &(*dist).inner };
        let (ptw, avg) = discrete::o_information(d);
        unsafe { *out_avg = avg };
        fill_local_by_dist(d, &ptw, out_local)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_description_complexity(
    dist: *const nthwise_discrete_dist_t,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if dist.is_null() {
            return Err(err_null("dist"));
        }
        if out_avg.is_null() {
            return Err(err_null("out_avg"));
        }
        let d = unsafe { &(*dist).inner };
        let (ptw, avg) = discrete::description_complexity(d);
        unsafe { *out_avg = avg };
        fill_local_by_dist(d, &ptw, out_local)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_co_information(
    dist: *const nthwise_discrete_dist_t,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if dist.is_null() {
            return Err(err_null("dist"));
        }
        if out_avg.is_null() {
            return Err(err_null("out_avg"));
        }
        let d = unsafe { &(*dist).inner };
        check_subset_size(d.n_vars).map_err(err_arg)?;
        let (ptw, avg) = discrete::co_information(d);
        unsafe { *out_avg = avg };
        fill_local_by_dist(d, &ptw, out_local)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_tse_complexity(
    dist: *const nthwise_discrete_dist_t,
    num_samples: usize,
    seed: u64,
    out_val: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if dist.is_null() {
            return Err(err_null("dist"));
        }
        if out_val.is_null() {
            return Err(err_null("out_val"));
        }
        let d = unsafe { &(*dist).inner };
        unsafe { *out_val = discrete::tse_complexity(d, num_samples, seed) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_connected_information(
    dist: *const nthwise_discrete_dist_t,
    has_max_order: bool,
    maximum_order: usize,
    out_vals: *mut f64,
    out_len: *mut usize,
) -> nthwise_status_t {
    ffi_try(|| {
        if dist.is_null() {
            return Err(err_null("dist"));
        }
        let d = unsafe { &(*dist).inner };
        let mo = if has_max_order {
            Some(maximum_order)
        } else {
            None
        };
        let res = discrete::connected_information(d, mo).map_err(err_comp)?;
        if !out_len.is_null() {
            unsafe { *out_len = res.len() };
        }
        if !out_vals.is_null() {
            unsafe { copy_to_out(out_vals, &res, "out_vals")? };
        }
        Ok(())
    })
}

// =========================================================================
// Decompositions: PED, PID, PhiID, GID, I_dep
// =========================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_ped(
    dist: *const nthwise_discrete_dist_t,
    redundancy_function: *const c_char,
    out_res: *mut *mut nthwise_decomp_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if dist.is_null() {
            return Err(err_null("dist"));
        }
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let d = unsafe { &(*dist).inner };
        let rf = unsafe { cstr_to_str(redundancy_function, "redundancy_function")? };
        let (ptw, avg) = discrete::partial_entropy_decomposition(d, rf).map_err(err_comp)?;
        let res = nthwise_decomp_result_t::from_single_discrete(
            Some(ptw.into_iter().collect()),
            avg,
        );
        unsafe { *out_res = Box::into_raw(Box::new(res)) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_pid(
    dist: *const nthwise_discrete_dist_t,
    inputs: *const usize,
    n_inputs: usize,
    target: *const usize,
    n_target: usize,
    redundancy_function: *const c_char,
    out_res: *mut *mut nthwise_decomp_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if dist.is_null() {
            return Err(err_null("dist"));
        }
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let d = unsafe { &(*dist).inner };
        let inp = unsafe { slice_from_ptr(inputs, n_inputs, "inputs")? };
        let tgt = unsafe { slice_from_ptr(target, n_target, "target")? };
        let rf = unsafe { cstr_to_str(redundancy_function, "redundancy_function")? };
        let (ptw_opt, avg) =
            discrete::partial_information_decomposition(inp, tgt, d, rf).map_err(err_comp)?;
        let ptw_flat = ptw_opt.map(|entries| {
            entries
                .into_iter()
                .map(|((si, st), av)| {
                    let mut combined = si;
                    combined.extend_from_slice(&st);
                    (combined, av)
                })
                .collect()
        });
        let res = nthwise_decomp_result_t::from_single_discrete(ptw_flat, avg);
        unsafe { *out_res = Box::into_raw(Box::new(res)) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_phiid(
    dist: *const nthwise_discrete_dist_t,
    inputs: *const usize,
    n_inputs: usize,
    target: *const usize,
    n_target: usize,
    redundancy_function: *const c_char,
    out_res: *mut *mut nthwise_decomp_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if dist.is_null() {
            return Err(err_null("dist"));
        }
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let d = unsafe { &(*dist).inner };
        let inp = unsafe { slice_from_ptr(inputs, n_inputs, "inputs")? };
        let tgt = unsafe { slice_from_ptr(target, n_target, "target")? };
        let rf = unsafe { cstr_to_str(redundancy_function, "redundancy_function")? };
        let (ptw_opt, avg) =
            discrete::integrated_information_decomposition(inp, tgt, d, rf).map_err(err_comp)?;
        let ptw_flat = ptw_opt.map(|entries| {
            entries
                .into_iter()
                .map(|((si, st), av)| {
                    let mut combined = si;
                    combined.extend_from_slice(&st);
                    (combined, av)
                })
                .collect()
        });
        let res = nthwise_decomp_result_t::from_product_discrete(ptw_flat, avg);
        unsafe { *out_res = Box::into_raw(Box::new(res)) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_gid(
    post: *const nthwise_discrete_dist_t,
    prior: *const nthwise_discrete_dist_t,
    redundancy_function: *const c_char,
    out_res: *mut *mut nthwise_decomp_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if post.is_null() {
            return Err(err_null("post"));
        }
        if prior.is_null() {
            return Err(err_null("prior"));
        }
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let p = unsafe { &(*post).inner };
        let q = unsafe { &(*prior).inner };
        let rf = unsafe { cstr_to_str(redundancy_function, "redundancy_function")? };
        let (ptw, avg) =
            discrete::generalized_information_decomposition(p, q, rf).map_err(err_comp)?;
        let res = nthwise_decomp_result_t::from_single_discrete(
            Some(ptw.into_iter().collect()),
            avg,
        );
        unsafe { *out_res = Box::into_raw(Box::new(res)) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_idep_pid(
    dist: *const nthwise_discrete_dist_t,
    input_0: *const usize,
    n_input_0: usize,
    input_1: *const usize,
    n_input_1: usize,
    target: *const usize,
    n_target: usize,
    out_res: *mut nthwise_idep_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if dist.is_null() {
            return Err(err_null("dist"));
        }
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let d = unsafe { &(*dist).inner };
        let i0 = unsafe { slice_from_ptr(input_0, n_input_0, "input_0")? };
        let i1 = unsafe { slice_from_ptr(input_1, n_input_1, "input_1")? };
        let tgt = unsafe { slice_from_ptr(target, n_target, "target")? };
        let res = discrete::idep_partial_information_decomposition(i0, i1, tgt, d)
            .map_err(err_comp)?;
        unsafe { *out_res = res.into() };
        Ok(())
    })
}

// =========================================================================
// Alpha-synergy & Spectra
// =========================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_alpha_synergistic_entropy(
    dist: *const nthwise_discrete_dist_t,
    alpha: usize,
    has_num_samples: bool,
    num_samples: usize,
    definition: *const c_char,
    seed: u64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if dist.is_null() {
            return Err(err_null("dist"));
        }
        let d = unsafe { &(*dist).inner };
        let def = unsafe { cstr_to_str(definition, "definition")? };
        let ns = if has_num_samples { Some(num_samples) } else { None };
        let map = discrete::alpha_synergistic_entropy(d, alpha, ns, def, seed).map_err(err_comp)?;
        if !out_avg.is_null() {
            let avg: f64 = d
                .states
                .iter()
                .zip(&d.probs)
                .map(|(s, &p)| p * map.get(s).copied().unwrap_or(0.0))
                .sum();
            unsafe { *out_avg = avg };
        }
        fill_local_by_dist(d, &map, out_local)
    })
}

fn fill_spectra_by_dist(
    dist: &DiscreteDist,
    map: &rustc_hash::FxHashMap<State, Vec<f64>>,
    out_avg: *mut f64,
    out_local_rowmajor: *mut f64,
) -> Result<(), (nthwise_status_t, String)> {
    let n_vars = dist.n_vars;
    if !out_avg.is_null() {
        let mut avg = vec![0.0; n_vars];
        for (s, &p) in dist.states.iter().zip(&dist.probs) {
            if let Some(row) = map.get(s) {
                for (j, &v) in row.iter().enumerate() {
                    avg[j] += p * v;
                }
            }
        }
        unsafe { copy_to_out(out_avg, &avg, "out_avg")? };
    }
    if !out_local_rowmajor.is_null() {
        let mut flat = Vec::with_capacity(dist.states.len() * n_vars);
        for s in &dist.states {
            if let Some(row) = map.get(s) {
                flat.extend_from_slice(row);
            } else {
                flat.extend(std::iter::repeat_n(0.0, n_vars));
            }
        }
        unsafe { copy_to_out(out_local_rowmajor, &flat, "out_local_rowmajor")? };
    }
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_partial_entropy_spectra(
    dist: *const nthwise_discrete_dist_t,
    has_num_samples: bool,
    num_samples: usize,
    definition: *const c_char,
    seed: u64,
    out_avg: *mut f64,
    out_local_rowmajor: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if dist.is_null() {
            return Err(err_null("dist"));
        }
        let d = unsafe { &(*dist).inner };
        let def = unsafe { cstr_to_str(definition, "definition")? };
        let ns = if has_num_samples { Some(num_samples) } else { None };
        let map = discrete::partial_entropy_spectra(d, ns, def, seed).map_err(err_comp)?;
        fill_spectra_by_dist(d, &map, out_avg, out_local_rowmajor)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_partial_kl_spectra(
    post: *const nthwise_discrete_dist_t,
    prior: *const nthwise_discrete_dist_t,
    has_num_samples: bool,
    num_samples: usize,
    definition: *const c_char,
    seed: u64,
    out_avg: *mut f64,
    out_local_rowmajor: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if post.is_null() {
            return Err(err_null("post"));
        }
        if prior.is_null() {
            return Err(err_null("prior"));
        }
        let p = unsafe { &(*post).inner };
        let q = unsafe { &(*prior).inner };
        let def = unsafe { cstr_to_str(definition, "definition")? };
        let ns = if has_num_samples { Some(num_samples) } else { None };
        let map =
            discrete::partial_kullback_leibler_spectra(p, q, ns, def, seed).map_err(err_comp)?;
        fill_spectra_by_dist(p, &map, out_avg, out_local_rowmajor)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_partial_tc_spectra(
    dist: *const nthwise_discrete_dist_t,
    has_num_samples: bool,
    num_samples: usize,
    definition: *const c_char,
    seed: u64,
    out_avg: *mut f64,
    out_local_rowmajor: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if dist.is_null() {
            return Err(err_null("dist"));
        }
        let d = unsafe { &(*dist).inner };
        let def = unsafe { cstr_to_str(definition, "definition")? };
        let ns = if has_num_samples { Some(num_samples) } else { None };
        let map =
            discrete::partial_total_correlation_spectra(d, ns, def, seed).map_err(err_comp)?;
        fill_spectra_by_dist(d, &map, out_avg, out_local_rowmajor)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_partial_info_spectra(
    dist: *const nthwise_discrete_dist_t,
    inputs: *const usize,
    n_inputs: usize,
    target: *const usize,
    n_target: usize,
    has_num_samples: bool,
    num_samples: usize,
    definition: *const c_char,
    seed: u64,
    out_vals: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if dist.is_null() {
            return Err(err_null("dist"));
        }
        let d = unsafe { &(*dist).inner };
        let inp = unsafe { slice_from_ptr(inputs, n_inputs, "inputs")? };
        let tgt = unsafe { slice_from_ptr(target, n_target, "target")? };
        let def = unsafe { cstr_to_str(definition, "definition")? };
        let ns = if has_num_samples { Some(num_samples) } else { None };
        let res = discrete::partial_information_spectra(inp, tgt, d, ns, def, seed)
            .map_err(err_comp)?;
        unsafe { copy_to_out(out_vals, &res, "out_vals") }
    })
}

// =========================================================================
// Lempel-Ziv & Bias-Corrected Estimators
// =========================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_lz_complexity(
    seq: *const u64,
    len: usize,
    out_val: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_val.is_null() {
            return Err(err_null("out_val"));
        }
        let s = unsafe { slice_from_ptr(seq, len, "seq")? };
        let (val, _) = discrete::lempel_ziv_complexity(s, false);
        unsafe { *out_val = val };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_lz_mutual_information(
    x: *const u64,
    y: *const u64,
    len: usize,
    out_val: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_val.is_null() {
            return Err(err_null("out_val"));
        }
        let xs = unsafe { slice_from_ptr(x, len, "x")? };
        let ys = unsafe { slice_from_ptr(y, len, "y")? };
        unsafe { *out_val = discrete::lempel_ziv_mutual_information(xs, ys) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_conditional_lz_complexity(
    x: *const u64,
    y: *const u64,
    len: usize,
    out_val: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_val.is_null() {
            return Err(err_null("out_val"));
        }
        let xs = unsafe { slice_from_ptr(x, len, "x")? };
        let ys = unsafe { slice_from_ptr(y, len, "y")? };
        unsafe { *out_val = discrete::conditional_lempel_ziv_complexity(xs, ys) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_lz_total_correlation(
    data: *const i64,
    n_vars: usize,
    n_samples: usize,
    out_val: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_val.is_null() {
            return Err(err_null("out_val"));
        }
        let arr = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        unsafe { *out_val = discrete::lempel_ziv_total_correlation(&arr) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_lz_delta_k(
    k: i64,
    data: *const i64,
    n_vars: usize,
    n_samples: usize,
    out_val: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_val.is_null() {
            return Err(err_null("out_val"));
        }
        let arr = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        unsafe { *out_val = discrete::lempel_ziv_delta_k(k, &arr) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_lz_dual_total_correlation(
    data: *const i64,
    n_vars: usize,
    n_samples: usize,
    out_val: *mut f64,
) -> nthwise_status_t {
    unsafe { nthwise_discrete_lz_delta_k(1, data, n_vars, n_samples, out_val) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_lz_s_information(
    data: *const i64,
    n_vars: usize,
    n_samples: usize,
    out_val: *mut f64,
) -> nthwise_status_t {
    unsafe { nthwise_discrete_lz_delta_k(0, data, n_vars, n_samples, out_val) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_lz_o_information(
    data: *const i64,
    n_vars: usize,
    n_samples: usize,
    out_val: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_val.is_null() {
            return Err(err_null("out_val"));
        }
        let arr = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        unsafe { *out_val = -discrete::lempel_ziv_delta_k(2, &arr) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_cross_lz_complexity(
    x: *const u64,
    x_len: usize,
    y: *const u64,
    y_len: usize,
    method: *const c_char,
    out_val: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_val.is_null() {
            return Err(err_null("out_val"));
        }
        let xs = unsafe { slice_from_ptr(x, x_len, "x")? };
        let ys = unsafe { slice_from_ptr(y, y_len, "y")? };
        let m = if method.is_null() {
            "lz78"
        } else {
            unsafe { cstr_to_str(method, "method")? }
        };
        let val = match m {
            "lz78" => discrete::cross_lempel_ziv_complexity(xs, ys),
            "syntropy" => discrete::syntropy_cross_lempel_ziv_complexity(xs, ys),
            _ => return Err(err_arg("method must be 'lz78' or 'syntropy'")),
        };
        unsafe { *out_val = val };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_miller_madow_entropy(
    data: *const i64,
    n_vars: usize,
    n_samples: usize,
    out_val: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_val.is_null() {
            return Err(err_null("out_val"));
        }
        let arr = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        unsafe { *out_val = discrete::miller_madow_entropy(&arr) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_grassberger_entropy(
    data: *const i64,
    n_vars: usize,
    n_samples: usize,
    out_val: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_val.is_null() {
            return Err(err_null("out_val"));
        }
        let arr = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        unsafe { *out_val = discrete::grassberger_entropy(&arr) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_chao_shen_entropy(
    data: *const i64,
    n_vars: usize,
    n_samples: usize,
    out_val: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_val.is_null() {
            return Err(err_null("out_val"));
        }
        let arr = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        unsafe { *out_val = discrete::chao_shen_entropy(&arr) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_dirichlet_entropy(
    data: *const i64,
    n_vars: usize,
    n_samples: usize,
    alphabet_rowmajor: *const i64,
    alphabet_len: usize,
    has_alpha: bool,
    alpha: f64,
    out_val: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_val.is_null() {
            return Err(err_null("out_val"));
        }
        let arr = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let alpha_vec: Option<Vec<State>> = if !alphabet_rowmajor.is_null() {
            let total = alphabet_len
                .checked_mul(n_vars)
                .ok_or_else(|| err_arg("Alphabet shape overflow"))?;
            let flat = unsafe { slice_from_ptr(alphabet_rowmajor, total, "alphabet_rowmajor")? };
            Some(
                (0..alphabet_len)
                    .map(|i| flat[i * n_vars..(i + 1) * n_vars].to_vec())
                    .collect(),
            )
        } else {
            None
        };
        let a_opt = if has_alpha { Some(alpha) } else { None };
        let h = discrete::dirichlet_entropy(&arr, alpha_vec.as_deref(), a_opt);
        if !h.is_finite() {
            return Err(err_comp(
                "Invalid Dirichlet concentration, observations or alphabet",
            ));
        }
        unsafe { *out_val = h };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_discrete_panzeri_treves_mi(
    data: *const i64,
    n_vars: usize,
    n_samples: usize,
    idxs_x: *const usize,
    n_x: usize,
    idxs_y: *const usize,
    n_y: usize,
    out_val: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_val.is_null() {
            return Err(err_null("out_val"));
        }
        let arr = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let ix = unsafe { slice_from_ptr(idxs_x, n_x, "idxs_x")? };
        let iy = unsafe { slice_from_ptr(idxs_y, n_y, "idxs_y")? };
        check_indices(n_vars, &[ix, iy]).map_err(err_arg)?;
        unsafe { *out_val = discrete::panzeri_treves_mutual_information(ix, iy, &arr) };
        Ok(())
    })
}
