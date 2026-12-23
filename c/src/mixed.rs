//! C99 FFI bindings for `nthwise::mixed`.

use crate::types::{nthwise_decomp_result_t, nthwise_idep_result_t};
use crate::{
    array2_from_ptr, copy_array2_rowmajor, copy_to_out, cstr_to_str, err_comp, err_null, ffi_try,
    nthwise_status_t, opt_slice_from_ptr, slice_from_ptr,
};
use nthwise::gaussian::{ContinuousPhiIdOutput, ContinuousPidOutput};
use nthwise::mixed;
use std::ffi::c_char;

// =========================================================================
// Shannon measures
// =========================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_mixed_shannon_entropy(
    discrete_vars: *const i64,
    n_disc: usize,
    continuous_vars: *const f64,
    n_cont: usize,
    n_samples: usize,
    continuous_estimator: *const c_char,
    k: usize,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let dv = unsafe { array2_from_ptr(discrete_vars, n_disc, n_samples, "discrete_vars")? };
        let cv = unsafe { array2_from_ptr(continuous_vars, n_cont, n_samples, "continuous_vars")? };
        let est = unsafe { cstr_to_str(continuous_estimator, "continuous_estimator")? };
        let (ptw, avg) = mixed::shannon_entropy(&dv, &cv, est, k).map_err(err_comp)?;
        if !out_avg.is_null() {
            unsafe { *out_avg = avg };
        }
        if !out_local.is_null() {
            unsafe { copy_array2_rowmajor(out_local, &ptw, "out_local")? };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_mixed_conditional_entropy(
    discrete_vars: *const i64,
    n_disc: usize,
    continuous_vars: *const f64,
    n_cont: usize,
    n_samples: usize,
    conditional: *const c_char,
    continuous_estimator: *const c_char,
    k: usize,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let dv = unsafe { array2_from_ptr(discrete_vars, n_disc, n_samples, "discrete_vars")? };
        let cv = unsafe { array2_from_ptr(continuous_vars, n_cont, n_samples, "continuous_vars")? };
        let cond = unsafe { cstr_to_str(conditional, "conditional")? };
        let est = unsafe { cstr_to_str(continuous_estimator, "continuous_estimator")? };
        let (ptw, avg) = mixed::conditional_entropy(&dv, &cv, cond, est, k).map_err(err_comp)?;
        if !out_avg.is_null() {
            unsafe { *out_avg = avg };
        }
        if !out_local.is_null() {
            unsafe { copy_array2_rowmajor(out_local, &ptw, "out_local")? };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_mixed_mutual_information(
    discrete_vars: *const i64,
    n_disc: usize,
    continuous_vars: *const f64,
    n_cont: usize,
    n_samples: usize,
    continuous_estimator: *const c_char,
    k: usize,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let dv = unsafe { array2_from_ptr(discrete_vars, n_disc, n_samples, "discrete_vars")? };
        let cv = unsafe { array2_from_ptr(continuous_vars, n_cont, n_samples, "continuous_vars")? };
        let est = unsafe { cstr_to_str(continuous_estimator, "continuous_estimator")? };
        let (ptw, avg) = mixed::mutual_information(&dv, &cv, est, k).map_err(err_comp)?;
        if !out_avg.is_null() {
            unsafe { *out_avg = avg };
        }
        if !out_local.is_null() {
            unsafe { copy_array2_rowmajor(out_local, &ptw, "out_local")? };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_mixed_conditional_mutual_information(
    idxs_x: *const usize,
    n_x: usize,
    idxs_y: *const usize,
    n_y: usize,
    idxs_z: *const usize,
    n_z: usize,
    discrete_vars: *const i64,
    n_disc: usize,
    continuous_vars: *const f64,
    n_cont: usize,
    n_samples: usize,
    continuous_estimator: *const c_char,
    k: usize,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let ix = unsafe { slice_from_ptr(idxs_x, n_x, "idxs_x")? };
        let iy = unsafe { slice_from_ptr(idxs_y, n_y, "idxs_y")? };
        let iz = unsafe { slice_from_ptr(idxs_z, n_z, "idxs_z")? };
        let dv = unsafe { array2_from_ptr(discrete_vars, n_disc, n_samples, "discrete_vars")? };
        let cv = unsafe { array2_from_ptr(continuous_vars, n_cont, n_samples, "continuous_vars")? };
        let est = unsafe { cstr_to_str(continuous_estimator, "continuous_estimator")? };
        let (ptw, avg) =
            mixed::conditional_mutual_information(ix, iy, iz, &dv, &cv, est, k).map_err(err_comp)?;
        if !out_avg.is_null() {
            unsafe { *out_avg = avg };
        }
        if !out_local.is_null() {
            unsafe { copy_array2_rowmajor(out_local, &ptw, "out_local")? };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_mixed_kl_divergence(
    discrete_posterior: *const i64,
    n_disc: usize,
    continuous_posterior: *const f64,
    n_cont: usize,
    n_post_samples: usize,
    discrete_prior: *const i64,
    continuous_prior: *const f64,
    n_prior_samples: usize,
    continuous_estimator: *const c_char,
    k: usize,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let dp = unsafe {
            array2_from_ptr(discrete_posterior, n_disc, n_post_samples, "discrete_posterior")?
        };
        let cp = unsafe {
            array2_from_ptr(continuous_posterior, n_cont, n_post_samples, "continuous_posterior")?
        };
        let dq = unsafe {
            array2_from_ptr(discrete_prior, n_disc, n_prior_samples, "discrete_prior")?
        };
        let cq = unsafe {
            array2_from_ptr(continuous_prior, n_cont, n_prior_samples, "continuous_prior")?
        };
        let est = unsafe { cstr_to_str(continuous_estimator, "continuous_estimator")? };
        let (ptw, avg) =
            mixed::kullback_leibler_divergence(&dp, &cp, &dq, &cq, est, k).map_err(err_comp)?;
        if !out_avg.is_null() {
            unsafe { *out_avg = avg };
        }
        if !out_local.is_null() {
            unsafe { copy_array2_rowmajor(out_local, &ptw, "out_local")? };
        }
        Ok(())
    })
}

// =========================================================================
// Multivariate MI
// =========================================================================

macro_rules! mixed_multi_fn {
    ($fn_name:ident, $rust_fn:path) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $fn_name(
            discrete_vars: *const i64,
            n_disc: usize,
            continuous_vars: *const f64,
            n_cont: usize,
            n_samples: usize,
            idxs: *const usize,
            n_idxs: usize,
            continuous_estimator: *const c_char,
            k: usize,
            out_avg: *mut f64,
            out_local: *mut f64,
        ) -> nthwise_status_t {
            ffi_try(|| {
                let dv = unsafe { array2_from_ptr(discrete_vars, n_disc, n_samples, "discrete_vars")? };
                let cv = unsafe { array2_from_ptr(continuous_vars, n_cont, n_samples, "continuous_vars")? };
                let id = unsafe { opt_slice_from_ptr(idxs, n_idxs) };
                let est = unsafe { cstr_to_str(continuous_estimator, "continuous_estimator")? };
                let (ptw, avg) = $rust_fn(&dv, &cv, id, est, k).map_err(err_comp)?;
                if !out_avg.is_null() {
                    unsafe { *out_avg = avg };
                }
                if !out_local.is_null() {
                    unsafe { copy_array2_rowmajor(out_local, &ptw, "out_local")? };
                }
                Ok(())
            })
        }
    };
}

mixed_multi_fn!(nthwise_mixed_total_correlation, mixed::total_correlation);
mixed_multi_fn!(nthwise_mixed_dual_total_correlation, mixed::dual_total_correlation);
mixed_multi_fn!(nthwise_mixed_s_information, mixed::s_information);
mixed_multi_fn!(nthwise_mixed_o_information, mixed::o_information);
mixed_multi_fn!(nthwise_mixed_description_complexity, mixed::description_complexity);
mixed_multi_fn!(nthwise_mixed_co_information, mixed::co_information);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_mixed_tse_complexity(
    discrete_vars: *const i64,
    n_disc: usize,
    continuous_vars: *const f64,
    n_cont: usize,
    n_samples: usize,
    num_samples: usize,
    idxs: *const usize,
    n_idxs: usize,
    continuous_estimator: *const c_char,
    k: usize,
    seed: u64,
    out_val: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_val.is_null() {
            return Err(err_null("out_val"));
        }
        let dv = unsafe { array2_from_ptr(discrete_vars, n_disc, n_samples, "discrete_vars")? };
        let cv = unsafe { array2_from_ptr(continuous_vars, n_cont, n_samples, "continuous_vars")? };
        let id = unsafe { opt_slice_from_ptr(idxs, n_idxs) };
        let est = unsafe { cstr_to_str(continuous_estimator, "continuous_estimator")? };
        let val = mixed::tse_complexity(&dv, &cv, num_samples, id, est, k, seed).map_err(err_comp)?;
        unsafe { *out_val = val };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_mixed_connected_information(
    discrete_vars: *const i64,
    n_disc: usize,
    continuous_vars: *const f64,
    n_cont: usize,
    n_samples: usize,
    idxs: *const usize,
    n_idxs: usize,
    has_max_order: bool,
    maximum_order: usize,
    continuous_estimator: *const c_char,
    k: usize,
    has_n_bins: bool,
    n_bins: usize,
    out_vals: *mut f64,
    out_len: *mut usize,
) -> nthwise_status_t {
    ffi_try(|| {
        let dv = unsafe { array2_from_ptr(discrete_vars, n_disc, n_samples, "discrete_vars")? };
        let cv = unsafe { array2_from_ptr(continuous_vars, n_cont, n_samples, "continuous_vars")? };
        let id = unsafe { opt_slice_from_ptr(idxs, n_idxs) };
        let est = unsafe { cstr_to_str(continuous_estimator, "continuous_estimator")? };
        let mo = if has_max_order { Some(maximum_order) } else { None };
        let nb = if has_n_bins { Some(n_bins) } else { None };
        let res = mixed::connected_information(&dv, &cv, id, mo, est, k, nb).map_err(err_comp)?;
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
// Decompositions
// =========================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_mixed_ped(
    discrete_vars: *const i64,
    n_disc: usize,
    continuous_vars: *const f64,
    n_cont: usize,
    n_samples: usize,
    inputs: *const usize,
    n_inputs: usize,
    continuous_estimator: *const c_char,
    k: usize,
    out_res: *mut *mut nthwise_decomp_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let dv = unsafe { array2_from_ptr(discrete_vars, n_disc, n_samples, "discrete_vars")? };
        let cv = unsafe { array2_from_ptr(continuous_vars, n_cont, n_samples, "continuous_vars")? };
        let inp = unsafe { opt_slice_from_ptr(inputs, n_inputs) };
        let est = unsafe { cstr_to_str(continuous_estimator, "continuous_estimator")? };
        let (ptw, avg) =
            mixed::partial_entropy_decomposition(&dv, &cv, inp, est, k).map_err(err_comp)?;
        let res = nthwise_decomp_result_t::from_single_continuous(ptw, avg);
        unsafe { *out_res = Box::into_raw(Box::new(res)) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_mixed_pid(
    inputs: *const usize,
    n_inputs: usize,
    target: *const usize,
    n_target: usize,
    discrete_vars: *const i64,
    n_disc: usize,
    continuous_vars: *const f64,
    n_cont: usize,
    n_samples: usize,
    redundancy_function: *const c_char,
    continuous_estimator: *const c_char,
    k: usize,
    out_res: *mut *mut nthwise_decomp_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let inp = unsafe { slice_from_ptr(inputs, n_inputs, "inputs")? };
        let tgt = unsafe { slice_from_ptr(target, n_target, "target")? };
        let dv = unsafe { array2_from_ptr(discrete_vars, n_disc, n_samples, "discrete_vars")? };
        let cv = unsafe { array2_from_ptr(continuous_vars, n_cont, n_samples, "continuous_vars")? };
        let rf = unsafe { cstr_to_str(redundancy_function, "redundancy_function")? };
        let est = unsafe { cstr_to_str(continuous_estimator, "continuous_estimator")? };
        let out = mixed::partial_information_decomposition(inp, tgt, &dv, &cv, rf, est, k)
            .map_err(err_comp)?;
        let res = match out {
            ContinuousPidOutput::Mmi(avg) => nthwise_decomp_result_t::from_single_avg(avg),
            ContinuousPidOutput::Ipm(ptw, avg) => {
                nthwise_decomp_result_t::from_single_continuous(ptw, avg)
            }
        };
        unsafe { *out_res = Box::into_raw(Box::new(res)) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_mixed_phiid(
    inputs: *const usize,
    n_inputs: usize,
    target: *const usize,
    n_target: usize,
    discrete_vars: *const i64,
    n_disc: usize,
    continuous_vars: *const f64,
    n_cont: usize,
    n_samples: usize,
    redundancy_function: *const c_char,
    continuous_estimator: *const c_char,
    k: usize,
    out_res: *mut *mut nthwise_decomp_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let inp = unsafe { slice_from_ptr(inputs, n_inputs, "inputs")? };
        let tgt = unsafe { slice_from_ptr(target, n_target, "target")? };
        let dv = unsafe { array2_from_ptr(discrete_vars, n_disc, n_samples, "discrete_vars")? };
        let cv = unsafe { array2_from_ptr(continuous_vars, n_cont, n_samples, "continuous_vars")? };
        let rf = unsafe { cstr_to_str(redundancy_function, "redundancy_function")? };
        let est = unsafe { cstr_to_str(continuous_estimator, "continuous_estimator")? };
        let out = mixed::integrated_information_decomposition(inp, tgt, &dv, &cv, rf, est, k)
            .map_err(err_comp)?;
        let res = match out {
            ContinuousPhiIdOutput::Mmi(avg) => nthwise_decomp_result_t::from_product_avg(avg),
            ContinuousPhiIdOutput::Ipm(ptw, avg) => {
                nthwise_decomp_result_t::from_product_continuous(ptw, avg)
            }
        };
        unsafe { *out_res = Box::into_raw(Box::new(res)) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_mixed_gid(
    inputs: *const usize,
    n_inputs: usize,
    discrete_posterior: *const i64,
    n_disc: usize,
    continuous_posterior: *const f64,
    n_cont: usize,
    n_post_samples: usize,
    discrete_prior: *const i64,
    continuous_prior: *const f64,
    n_prior_samples: usize,
    continuous_estimator: *const c_char,
    k: usize,
    out_res: *mut *mut nthwise_decomp_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let inp = unsafe { opt_slice_from_ptr(inputs, n_inputs) };
        let dp = unsafe {
            array2_from_ptr(discrete_posterior, n_disc, n_post_samples, "discrete_posterior")?
        };
        let cp = unsafe {
            array2_from_ptr(continuous_posterior, n_cont, n_post_samples, "continuous_posterior")?
        };
        let dq = unsafe {
            array2_from_ptr(discrete_prior, n_disc, n_prior_samples, "discrete_prior")?
        };
        let cq = unsafe {
            array2_from_ptr(continuous_prior, n_cont, n_prior_samples, "continuous_prior")?
        };
        let est = unsafe { cstr_to_str(continuous_estimator, "continuous_estimator")? };
        let (ptw, avg) =
            mixed::generalized_information_decomposition(inp, &dp, &cp, &dq, &cq, est, k)
                .map_err(err_comp)?;
        let res = nthwise_decomp_result_t::from_single_continuous(ptw, avg);
        unsafe { *out_res = Box::into_raw(Box::new(res)) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_mixed_idep_pid(
    input_0: *const usize,
    n_input_0: usize,
    input_1: *const usize,
    n_input_1: usize,
    target: *const usize,
    n_target: usize,
    discrete_vars: *const i64,
    n_disc: usize,
    continuous_vars: *const f64,
    n_cont: usize,
    n_samples: usize,
    continuous_estimator: *const c_char,
    k: usize,
    has_n_bins: bool,
    n_bins: usize,
    seed: u64,
    out_res: *mut nthwise_idep_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let i0 = unsafe { slice_from_ptr(input_0, n_input_0, "input_0")? };
        let i1 = unsafe { slice_from_ptr(input_1, n_input_1, "input_1")? };
        let tgt = unsafe { slice_from_ptr(target, n_target, "target")? };
        let dv = unsafe { array2_from_ptr(discrete_vars, n_disc, n_samples, "discrete_vars")? };
        let cv = unsafe { array2_from_ptr(continuous_vars, n_cont, n_samples, "continuous_vars")? };
        let est = unsafe { cstr_to_str(continuous_estimator, "continuous_estimator")? };
        let nb = if has_n_bins { Some(n_bins) } else { None };
        let res = mixed::idep_partial_information_decomposition(
            i0, i1, tgt, &dv, &cv, est, k, nb, seed,
        )
        .map_err(err_comp)?;
        unsafe { *out_res = res.into() };
        Ok(())
    })
}

// =========================================================================
// Alpha-synergy, Spectra, Temporal rates
// =========================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_mixed_alpha_synergistic_entropy(
    discrete_vars: *const i64,
    n_disc: usize,
    continuous_vars: *const f64,
    n_cont: usize,
    n_samples: usize,
    idxs: *const usize,
    n_idxs: usize,
    alpha: usize,
    has_num_samples: bool,
    num_samples: usize,
    definition: *const c_char,
    continuous_estimator: *const c_char,
    k: usize,
    seed: u64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let dv = unsafe { array2_from_ptr(discrete_vars, n_disc, n_samples, "discrete_vars")? };
        let cv = unsafe { array2_from_ptr(continuous_vars, n_cont, n_samples, "continuous_vars")? };
        let id = unsafe { opt_slice_from_ptr(idxs, n_idxs) };
        let def = unsafe { cstr_to_str(definition, "definition")? };
        let est = unsafe { cstr_to_str(continuous_estimator, "continuous_estimator")? };
        let ns = if has_num_samples { Some(num_samples) } else { None };
        let (ptw, avg) =
            mixed::alpha_synergistic_entropy(&dv, &cv, id, alpha, ns, def, est, k, seed)
                .map_err(err_comp)?;
        if !out_avg.is_null() {
            unsafe { *out_avg = avg };
        }
        if !out_local.is_null() {
            unsafe { copy_array2_rowmajor(out_local, &ptw, "out_local")? };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_mixed_partial_entropy_spectra(
    discrete_vars: *const i64,
    n_disc: usize,
    continuous_vars: *const f64,
    n_cont: usize,
    n_samples: usize,
    idxs: *const usize,
    n_idxs: usize,
    has_num_samples: bool,
    num_samples: usize,
    definition: *const c_char,
    continuous_estimator: *const c_char,
    k: usize,
    seed: u64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let dv = unsafe { array2_from_ptr(discrete_vars, n_disc, n_samples, "discrete_vars")? };
        let cv = unsafe { array2_from_ptr(continuous_vars, n_cont, n_samples, "continuous_vars")? };
        let id = unsafe { opt_slice_from_ptr(idxs, n_idxs) };
        let def = unsafe { cstr_to_str(definition, "definition")? };
        let est = unsafe { cstr_to_str(continuous_estimator, "continuous_estimator")? };
        let ns = if has_num_samples { Some(num_samples) } else { None };
        let (ptw, avg) =
            mixed::partial_entropy_spectra(&dv, &cv, id, ns, def, est, k, seed).map_err(err_comp)?;
        if !out_avg.is_null() {
            unsafe { copy_to_out(out_avg, &avg, "out_avg")? };
        }
        if !out_local.is_null() {
            unsafe { copy_array2_rowmajor(out_local, &ptw, "out_local")? };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_mixed_partial_kl_spectra(
    discrete_posterior: *const i64,
    n_disc: usize,
    continuous_posterior: *const f64,
    n_cont: usize,
    n_post_samples: usize,
    discrete_prior: *const i64,
    continuous_prior: *const f64,
    n_prior_samples: usize,
    idxs: *const usize,
    n_idxs: usize,
    has_num_samples: bool,
    num_samples: usize,
    definition: *const c_char,
    continuous_estimator: *const c_char,
    k: usize,
    seed: u64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let dp = unsafe {
            array2_from_ptr(discrete_posterior, n_disc, n_post_samples, "discrete_posterior")?
        };
        let cp = unsafe {
            array2_from_ptr(continuous_posterior, n_cont, n_post_samples, "continuous_posterior")?
        };
        let dq = unsafe {
            array2_from_ptr(discrete_prior, n_disc, n_prior_samples, "discrete_prior")?
        };
        let cq = unsafe {
            array2_from_ptr(continuous_prior, n_cont, n_prior_samples, "continuous_prior")?
        };
        let id = unsafe { opt_slice_from_ptr(idxs, n_idxs) };
        let def = unsafe { cstr_to_str(definition, "definition")? };
        let est = unsafe { cstr_to_str(continuous_estimator, "continuous_estimator")? };
        let ns = if has_num_samples { Some(num_samples) } else { None };
        let (ptw, avg) =
            mixed::partial_kullback_leibler_spectra(&dp, &cp, &dq, &cq, id, ns, def, est, k, seed)
                .map_err(err_comp)?;
        if !out_avg.is_null() {
            unsafe { copy_to_out(out_avg, &avg, "out_avg")? };
        }
        if !out_local.is_null() {
            unsafe { copy_array2_rowmajor(out_local, &ptw, "out_local")? };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_mixed_partial_tc_spectra(
    discrete_vars: *const i64,
    n_disc: usize,
    continuous_vars: *const f64,
    n_cont: usize,
    n_samples: usize,
    idxs: *const usize,
    n_idxs: usize,
    has_num_samples: bool,
    num_samples: usize,
    definition: *const c_char,
    continuous_estimator: *const c_char,
    k: usize,
    seed: u64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let dv = unsafe { array2_from_ptr(discrete_vars, n_disc, n_samples, "discrete_vars")? };
        let cv = unsafe { array2_from_ptr(continuous_vars, n_cont, n_samples, "continuous_vars")? };
        let id = unsafe { opt_slice_from_ptr(idxs, n_idxs) };
        let def = unsafe { cstr_to_str(definition, "definition")? };
        let est = unsafe { cstr_to_str(continuous_estimator, "continuous_estimator")? };
        let ns = if has_num_samples { Some(num_samples) } else { None };
        let (ptw, avg) =
            mixed::partial_total_correlation_spectra(&dv, &cv, id, ns, def, est, k, seed)
                .map_err(err_comp)?;
        if !out_avg.is_null() {
            unsafe { copy_to_out(out_avg, &avg, "out_avg")? };
        }
        if !out_local.is_null() {
            unsafe { copy_array2_rowmajor(out_local, &ptw, "out_local")? };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_mixed_partial_info_spectra(
    inputs: *const usize,
    n_inputs: usize,
    target: *const usize,
    n_target: usize,
    discrete_vars: *const i64,
    n_disc: usize,
    continuous_vars: *const f64,
    n_cont: usize,
    n_samples: usize,
    has_num_samples: bool,
    num_samples: usize,
    definition: *const c_char,
    continuous_estimator: *const c_char,
    k: usize,
    seed: u64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let inp = unsafe { slice_from_ptr(inputs, n_inputs, "inputs")? };
        let tgt = unsafe { slice_from_ptr(target, n_target, "target")? };
        let dv = unsafe { array2_from_ptr(discrete_vars, n_disc, n_samples, "discrete_vars")? };
        let cv = unsafe { array2_from_ptr(continuous_vars, n_cont, n_samples, "continuous_vars")? };
        let def = unsafe { cstr_to_str(definition, "definition")? };
        let est = unsafe { cstr_to_str(continuous_estimator, "continuous_estimator")? };
        let ns = if has_num_samples { Some(num_samples) } else { None };
        let (ptw, avg) =
            mixed::partial_information_spectra(inp, tgt, &dv, &cv, ns, def, est, k, seed)
                .map_err(err_comp)?;
        if !out_avg.is_null() {
            unsafe { copy_to_out(out_avg, &avg, "out_avg")? };
        }
        if !out_local.is_null() {
            unsafe { copy_array2_rowmajor(out_local, &ptw, "out_local")? };
        }
        Ok(())
    })
}

macro_rules! mixed_rate_fn {
    ($fn_name:ident, $rust_fn:path) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $fn_name(
            idxs: *const usize,
            n_idxs: usize,
            discrete_vars: *const i64,
            n_disc: usize,
            continuous_vars: *const f64,
            n_cont: usize,
            n_samples: usize,
            lag: usize,
            continuous_estimator: *const c_char,
            k: usize,
            out_avg: *mut f64,
            out_local: *mut f64,
        ) -> nthwise_status_t {
            ffi_try(|| {
                let id = unsafe { opt_slice_from_ptr(idxs, n_idxs) };
                let dv = unsafe { array2_from_ptr(discrete_vars, n_disc, n_samples, "discrete_vars")? };
                let cv = unsafe { array2_from_ptr(continuous_vars, n_cont, n_samples, "continuous_vars")? };
                let est = unsafe { cstr_to_str(continuous_estimator, "continuous_estimator")? };
                let (ptw, avg) = $rust_fn(id, &dv, &cv, lag, est, k).map_err(err_comp)?;
                if !out_avg.is_null() {
                    unsafe { *out_avg = avg };
                }
                if !out_local.is_null() {
                    unsafe { copy_array2_rowmajor(out_local, &ptw, "out_local")? };
                }
                Ok(())
            })
        }
    };
}

mixed_rate_fn!(nthwise_mixed_shannon_entropy_rate, mixed::shannon_entropy_rate);
mixed_rate_fn!(nthwise_mixed_total_correlation_rate, mixed::total_correlation_rate);
mixed_rate_fn!(
    nthwise_mixed_dual_total_correlation_rate,
    mixed::dual_total_correlation_rate
);
mixed_rate_fn!(nthwise_mixed_s_information_rate, mixed::s_information_rate);
mixed_rate_fn!(nthwise_mixed_o_information_rate, mixed::o_information_rate);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_mixed_mutual_information_rate(
    idxs_x: *const usize,
    n_x: usize,
    idxs_y: *const usize,
    n_y: usize,
    discrete_vars: *const i64,
    n_disc: usize,
    continuous_vars: *const f64,
    n_cont: usize,
    n_samples: usize,
    lag: usize,
    continuous_estimator: *const c_char,
    k: usize,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let ix = unsafe { slice_from_ptr(idxs_x, n_x, "idxs_x")? };
        let iy = unsafe { slice_from_ptr(idxs_y, n_y, "idxs_y")? };
        let dv = unsafe { array2_from_ptr(discrete_vars, n_disc, n_samples, "discrete_vars")? };
        let cv = unsafe { array2_from_ptr(continuous_vars, n_cont, n_samples, "continuous_vars")? };
        let est = unsafe { cstr_to_str(continuous_estimator, "continuous_estimator")? };
        let (ptw, avg) =
            mixed::mutual_information_rate(ix, iy, &dv, &cv, lag, est, k).map_err(err_comp)?;
        if !out_avg.is_null() {
            unsafe { *out_avg = avg };
        }
        if !out_local.is_null() {
            unsafe { copy_array2_rowmajor(out_local, &ptw, "out_local")? };
        }
        Ok(())
    })
}
