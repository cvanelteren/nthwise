//! C99 FFI bindings for `nthwise::knn`.

use crate::types::{nthwise_decomp_result_t, nthwise_idep_result_t};
use crate::{
    array2_from_ptr, check_subset_size, copy_array2_rowmajor, copy_to_out, cstr_to_str, err_arg,
    err_comp, err_null, ffi_try, nthwise_status_t, opt_slice_from_ptr, slice_from_ptr,
};
use ndarray::ArrayView2;
use nthwise::gaussian::{ContinuousPhiIdOutput, ContinuousPidOutput};
use nthwise::knn;
use std::ffi::c_char;

fn check_query(
    data: &ArrayView2<f64>,
    k: usize,
    p: f64,
    groups: &[&[usize]],
) -> Result<(), String> {
    if k == 0 || k >= data.ncols() || p.is_nan() || p < 1.0 {
        return Err("Require 1 <= k < n_samples and p >= 1".into());
    }
    if data.nrows() == 0 || data.iter().any(|x| !x.is_finite()) {
        return Err("KNN requires finite data with at least one variable".into());
    }
    let mut seen = vec![false; data.nrows()];
    for group in groups {
        for &i in *group {
            if i >= data.nrows() || seen[i] {
                return Err("Select distinct, in-range variables".into());
            }
            seen[i] = true;
        }
    }
    Ok(())
}

fn require_finite(v: f64) -> Result<(), String> {
    if !v.is_finite() {
        return Err("KNN estimation requires positive finite k-th neighbor radii".into());
    }
    Ok(())
}

fn check_prior(
    post: &ArrayView2<f64>,
    prior: &ArrayView2<f64>,
    k: usize,
) -> Result<(), (nthwise_status_t, String)> {
    if post.nrows() != prior.nrows() || k > prior.ncols() || prior.iter().any(|x| !x.is_finite()) {
        return Err(err_arg(
            "Prior data need the same variables and at least k finite samples",
        ));
    }
    Ok(())
}

// =========================================================================
// Shannon measures
// =========================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_knn_differential_entropy(
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    k: usize,
    idxs: *const usize,
    n_idxs: usize,
    p: f64,
    noise_level: f64,
    seed: u64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let id = unsafe { opt_slice_from_ptr(idxs, n_idxs) };
        check_query(&d, k, p, &[id.unwrap_or_default()]).map_err(err_arg)?;
        if !noise_level.is_finite() || noise_level < 0.0 {
            return Err(err_arg("noise_level must be finite and nonnegative"));
        }
        let (ptw, avg) = knn::differential_entropy(&d, k, id, p, noise_level, seed);
        if !avg.is_finite() {
            return Err(err_comp(
                "Entropy requires positive finite k-th neighbor radii",
            ));
        }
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
pub unsafe extern "C" fn nthwise_knn_conditional_entropy(
    idxs_x: *const usize,
    n_x: usize,
    idxs_y: *const usize,
    n_y: usize,
    k: usize,
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    p: f64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let ix = unsafe { slice_from_ptr(idxs_x, n_x, "idxs_x")? };
        let iy = unsafe { slice_from_ptr(idxs_y, n_y, "idxs_y")? };
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        check_query(&d, k, p, &[ix, iy]).map_err(err_arg)?;
        let (ptw, avg) = knn::conditional_entropy(ix, iy, k, &d, p);
        if !avg.is_finite() {
            return Err(err_comp(
                "Conditional entropy requires positive finite k-th neighbor radii",
            ));
        }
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
pub unsafe extern "C" fn nthwise_knn_mutual_information(
    idxs_x: *const usize,
    n_x: usize,
    idxs_y: *const usize,
    n_y: usize,
    k: usize,
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    algorithm: usize,
    p: f64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let ix = unsafe { slice_from_ptr(idxs_x, n_x, "idxs_x")? };
        let iy = unsafe { slice_from_ptr(idxs_y, n_y, "idxs_y")? };
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let (ptw, avg) =
            knn::mutual_information(ix, iy, k, &d, algorithm, p).map_err(err_comp)?;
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
pub unsafe extern "C" fn nthwise_knn_mutual_information_1(
    idxs_x: *const usize,
    n_x: usize,
    idxs_y: *const usize,
    n_y: usize,
    k: usize,
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    p: f64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    unsafe {
        nthwise_knn_mutual_information(
            idxs_x, n_x, idxs_y, n_y, k, data, n_vars, n_samples, 1, p, out_avg, out_local,
        )
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_knn_mutual_information_2(
    idxs_x: *const usize,
    n_x: usize,
    idxs_y: *const usize,
    n_y: usize,
    k: usize,
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    p: f64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    unsafe {
        nthwise_knn_mutual_information(
            idxs_x, n_x, idxs_y, n_y, k, data, n_vars, n_samples, 2, p, out_avg, out_local,
        )
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_knn_conditional_mutual_information(
    idxs_x: *const usize,
    n_x: usize,
    idxs_y: *const usize,
    n_y: usize,
    idxs_z: *const usize,
    n_z: usize,
    k: usize,
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    p: f64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let ix = unsafe { slice_from_ptr(idxs_x, n_x, "idxs_x")? };
        let iy = unsafe { slice_from_ptr(idxs_y, n_y, "idxs_y")? };
        let iz = unsafe { slice_from_ptr(idxs_z, n_z, "idxs_z")? };
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        check_query(&d, k, p, &[ix, iy, iz]).map_err(err_arg)?;
        let (ptw, avg) = knn::conditional_mutual_information(ix, iy, iz, k, &d, p);
        require_finite(avg).map_err(err_comp)?;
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
pub unsafe extern "C" fn nthwise_knn_kl_divergence(
    posterior_data: *const f64,
    n_vars: usize,
    n_post_samples: usize,
    prior_data: *const f64,
    n_prior_samples: usize,
    k: usize,
    p: f64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let post = unsafe { array2_from_ptr(posterior_data, n_vars, n_post_samples, "posterior_data")? };
        let prior = unsafe { array2_from_ptr(prior_data, n_vars, n_prior_samples, "prior_data")? };
        check_query(&post, k, p, &[]).map_err(err_arg)?;
        check_prior(&post, &prior, k)?;
        let (ptw, avg) = knn::kullback_leibler_divergence(&post, &prior, k, p).map_err(err_comp)?;
        if !out_avg.is_null() {
            unsafe { *out_avg = avg };
        }
        if !out_local.is_null() {
            unsafe { copy_to_out(out_local, &ptw, "out_local")? };
        }
        Ok(())
    })
}

// =========================================================================
// Multivariate MI
// =========================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_knn_total_correlation(
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    k: usize,
    idxs: *const usize,
    n_idxs: usize,
    algorithm: usize,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let id = unsafe { opt_slice_from_ptr(idxs, n_idxs) };
        let (ptw, avg) = knn::total_correlation(&d, k, id, algorithm).map_err(err_comp)?;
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
pub unsafe extern "C" fn nthwise_knn_total_correlation_1(
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    k: usize,
    idxs: *const usize,
    n_idxs: usize,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    unsafe {
        nthwise_knn_total_correlation(
            data, n_vars, n_samples, k, idxs, n_idxs, 1, out_avg, out_local,
        )
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_knn_total_correlation_2(
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    k: usize,
    idxs: *const usize,
    n_idxs: usize,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    unsafe {
        nthwise_knn_total_correlation(
            data, n_vars, n_samples, k, idxs, n_idxs, 2, out_avg, out_local,
        )
    }
}

/// Precompute pointwise Kozachenko-Leonenko differential entropies for all
/// `2^n_vars - 1` nonempty subsets of variables in deterministic bitmask order:
/// row `mask - 1` (`1 <= mask < (1 << n_vars)`) stores the `n_samples` pointwise
/// entropies for subset `{i : (mask >> i) & 1 == 1}`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_knn_local_precompute_sources(
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    k: usize,
    p: f64,
    out_values: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_values.is_null() {
            return Err(err_null("out_values"));
        }
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        check_query(&d, k, p, &[]).map_err(err_arg)?;
        check_subset_size(n_vars).map_err(err_arg)?;
        let sources = knn::local_precompute_sources(&d, k, p);
        let n_subsets = (1usize << n_vars) - 1;
        let total = n_subsets
            .checked_mul(n_samples)
            .ok_or_else(|| err_arg("Output buffer overflow"))?;
        let mut flat = Vec::with_capacity(total);
        for mask in 1..=n_subsets {
            let subset: Vec<usize> = (0..n_vars).filter(|&i| (mask >> i) & 1 != 0).collect();
            let arr = sources
                .get(&subset)
                .ok_or_else(|| err_comp("Missing precomputed subset"))?;
            if arr.iter().any(|v| !v.is_finite()) {
                return Err(err_comp(
                    "KNN estimation requires positive finite k-th neighbor radii",
                ));
            }
            for &v in arr.iter() {
                flat.push(v);
            }
        }
        unsafe { copy_to_out(out_values, &flat, "out_values") }
    })
}

macro_rules! knn_multi_fn {
    ($fn_name:ident, $rust_fn:path) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $fn_name(
            data: *const f64,
            n_vars: usize,
            n_samples: usize,
            k: usize,
            idxs: *const usize,
            n_idxs: usize,
            out_avg: *mut f64,
            out_local: *mut f64,
        ) -> nthwise_status_t {
            ffi_try(|| {
                let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
                let id = unsafe { opt_slice_from_ptr(idxs, n_idxs) };
                check_query(&d, k, f64::INFINITY, &[id.unwrap_or_default()]).map_err(err_arg)?;
                let (ptw, avg) = $rust_fn(&d, k, id);
                require_finite(avg).map_err(err_comp)?;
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

knn_multi_fn!(nthwise_knn_dual_total_correlation, knn::dual_total_correlation);
knn_multi_fn!(nthwise_knn_s_information, knn::s_information);
knn_multi_fn!(nthwise_knn_o_information, knn::o_information);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_knn_description_complexity(
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    k: usize,
    idxs: *const usize,
    n_idxs: usize,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let id = unsafe { opt_slice_from_ptr(idxs, n_idxs) };
        check_query(&d, k, f64::INFINITY, &[id.unwrap_or_default()]).map_err(err_arg)?;
        if id.is_some_and(<[usize]>::is_empty) {
            return Err(err_arg("Description complexity needs at least one variable"));
        }
        let (ptw, avg) = knn::description_complexity(&d, k, id);
        require_finite(avg).map_err(err_comp)?;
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
pub unsafe extern "C" fn nthwise_knn_co_information(
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    k: usize,
    idxs: *const usize,
    n_idxs: usize,
    p: f64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let id = unsafe { opt_slice_from_ptr(idxs, n_idxs) };
        check_subset_size(id.map_or(n_vars, <[usize]>::len)).map_err(err_arg)?;
        check_query(&d, k, p, &[id.unwrap_or_default()]).map_err(err_arg)?;
        let (ptw, avg) = knn::co_information(&d, k, id, p);
        require_finite(avg).map_err(err_comp)?;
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
pub unsafe extern "C" fn nthwise_knn_tse_complexity(
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    k: usize,
    num_samples: usize,
    idxs: *const usize,
    n_idxs: usize,
    algorithm: usize,
    seed: u64,
    out_val: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_val.is_null() {
            return Err(err_null("out_val"));
        }
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let id = unsafe { opt_slice_from_ptr(idxs, n_idxs) };
        check_query(&d, k, f64::INFINITY, &[id.unwrap_or_default()]).map_err(err_arg)?;
        let val = knn::tse_complexity(&d, k, num_samples, id, algorithm, seed).map_err(err_comp)?;
        unsafe { *out_val = val };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_knn_connected_information(
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    k: usize,
    idxs: *const usize,
    n_idxs: usize,
    has_max_order: bool,
    maximum_order: usize,
    has_n_bins: bool,
    n_bins: usize,
    out_vals: *mut f64,
    out_len: *mut usize,
) -> nthwise_status_t {
    ffi_try(|| {
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let id = unsafe { opt_slice_from_ptr(idxs, n_idxs) };
        check_query(&d, k, f64::INFINITY, &[id.unwrap_or_default()]).map_err(err_arg)?;
        let mo = if has_max_order { Some(maximum_order) } else { None };
        let nb = if has_n_bins { Some(n_bins) } else { None };
        let res = knn::connected_information(&d, k, id, mo, nb).map_err(err_comp)?;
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
pub unsafe extern "C" fn nthwise_knn_ped(
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    k: usize,
    inputs: *const usize,
    n_inputs: usize,
    p: f64,
    out_res: *mut *mut nthwise_decomp_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let inp = unsafe { opt_slice_from_ptr(inputs, n_inputs) };
        check_query(&d, k, p, &[inp.unwrap_or_default()]).map_err(err_arg)?;
        let (ptw, avg) = knn::partial_entropy_decomposition(&d, k, inp, p).map_err(err_comp)?;
        let res = nthwise_decomp_result_t::from_single_continuous(ptw, avg);
        unsafe { *out_res = Box::into_raw(Box::new(res)) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_knn_pid(
    inputs: *const usize,
    n_inputs: usize,
    target: *const usize,
    n_target: usize,
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    k: usize,
    redundancy_function: *const c_char,
    algorithm: usize,
    p: f64,
    out_res: *mut *mut nthwise_decomp_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let inp = unsafe { slice_from_ptr(inputs, n_inputs, "inputs")? };
        let tgt = unsafe { slice_from_ptr(target, n_target, "target")? };
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        check_query(&d, k, p, &[inp, tgt]).map_err(err_arg)?;
        let rf = unsafe { cstr_to_str(redundancy_function, "redundancy_function")? };
        let out = knn::partial_information_decomposition(inp, tgt, &d, k, rf, algorithm, p)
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
pub unsafe extern "C" fn nthwise_knn_phiid(
    inputs: *const usize,
    n_inputs: usize,
    target: *const usize,
    n_target: usize,
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    k: usize,
    redundancy_function: *const c_char,
    algorithm: usize,
    p: f64,
    out_res: *mut *mut nthwise_decomp_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let inp = unsafe { slice_from_ptr(inputs, n_inputs, "inputs")? };
        let tgt = unsafe { slice_from_ptr(target, n_target, "target")? };
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        check_query(&d, k, p, &[inp, tgt]).map_err(err_arg)?;
        let rf = unsafe { cstr_to_str(redundancy_function, "redundancy_function")? };
        let out = knn::integrated_information_decomposition(inp, tgt, &d, k, rf, algorithm, p)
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
pub unsafe extern "C" fn nthwise_knn_gid(
    inputs: *const usize,
    n_inputs: usize,
    posterior_data: *const f64,
    n_vars: usize,
    n_post_samples: usize,
    prior_data: *const f64,
    n_prior_samples: usize,
    k: usize,
    p: f64,
    out_res: *mut *mut nthwise_decomp_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let inp = unsafe { slice_from_ptr(inputs, n_inputs, "inputs")? };
        let post = unsafe { array2_from_ptr(posterior_data, n_vars, n_post_samples, "posterior_data")? };
        let prior = unsafe { array2_from_ptr(prior_data, n_vars, n_prior_samples, "prior_data")? };
        check_query(&post, k, p, &[inp]).map_err(err_arg)?;
        check_prior(&post, &prior, k)?;
        let (ptw, avg) =
            knn::generalized_information_decomposition(inp, &post, &prior, k, p)
                .map_err(err_comp)?;
        let res = nthwise_decomp_result_t::from_single_continuous(ptw, avg);
        unsafe { *out_res = Box::into_raw(Box::new(res)) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_knn_idep_pid(
    input_0: *const usize,
    n_input_0: usize,
    input_1: *const usize,
    n_input_1: usize,
    target: *const usize,
    n_target: usize,
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    k: usize,
    algorithm: usize,
    p: f64,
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
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        check_query(&d, k, p, &[tgt, i0, i1]).map_err(err_arg)?;
        let nb = if has_n_bins { Some(n_bins) } else { None };
        let res = knn::idep_partial_information_decomposition(i0, i1, tgt, &d, k, algorithm, p, nb, seed)
            .map_err(err_comp)?;
        unsafe { *out_res = res.into() };
        Ok(())
    })
}

// =========================================================================
// Alpha-synergy & Spectra
// =========================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_knn_alpha_synergistic_entropy(
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    k: usize,
    idxs: *const usize,
    n_idxs: usize,
    alpha: usize,
    has_num_samples: bool,
    num_samples: usize,
    definition: *const c_char,
    p: f64,
    seed: u64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let id = unsafe { opt_slice_from_ptr(idxs, n_idxs) };
        check_query(&d, k, p, &[id.unwrap_or_default()]).map_err(err_arg)?;
        let def = unsafe { cstr_to_str(definition, "definition")? };
        let ns = if has_num_samples { Some(num_samples) } else { None };
        let (ptw, avg) =
            knn::alpha_synergistic_entropy(&d, k, id, alpha, ns, def, p, seed).map_err(err_comp)?;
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
pub unsafe extern "C" fn nthwise_knn_partial_entropy_spectra(
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    k: usize,
    idxs: *const usize,
    n_idxs: usize,
    has_num_samples: bool,
    num_samples: usize,
    definition: *const c_char,
    p: f64,
    seed: u64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let id = unsafe { opt_slice_from_ptr(idxs, n_idxs) };
        check_query(&d, k, p, &[id.unwrap_or_default()]).map_err(err_arg)?;
        let def = unsafe { cstr_to_str(definition, "definition")? };
        let ns = if has_num_samples { Some(num_samples) } else { None };
        let (ptw, avg) =
            knn::partial_entropy_spectra(&d, k, id, ns, def, p, seed).map_err(err_comp)?;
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
pub unsafe extern "C" fn nthwise_knn_partial_kl_spectra(
    posterior_data: *const f64,
    n_vars: usize,
    n_post_samples: usize,
    prior_data: *const f64,
    n_prior_samples: usize,
    k: usize,
    idxs: *const usize,
    n_idxs: usize,
    has_num_samples: bool,
    num_samples: usize,
    definition: *const c_char,
    p: f64,
    seed: u64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let post = unsafe { array2_from_ptr(posterior_data, n_vars, n_post_samples, "posterior_data")? };
        let prior = unsafe { array2_from_ptr(prior_data, n_vars, n_prior_samples, "prior_data")? };
        let id = unsafe { opt_slice_from_ptr(idxs, n_idxs) };
        check_query(&post, k, p, &[id.unwrap_or_default()]).map_err(err_arg)?;
        check_prior(&post, &prior, k)?;
        let def = unsafe { cstr_to_str(definition, "definition")? };
        let ns = if has_num_samples { Some(num_samples) } else { None };
        let (ptw, avg) =
            knn::partial_kullback_leibler_spectra(&post, &prior, k, id, ns, def, p, seed)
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
pub unsafe extern "C" fn nthwise_knn_partial_tc_spectra(
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    k: usize,
    idxs: *const usize,
    n_idxs: usize,
    has_num_samples: bool,
    num_samples: usize,
    definition: *const c_char,
    p: f64,
    seed: u64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let id = unsafe { opt_slice_from_ptr(idxs, n_idxs) };
        check_query(&d, k, p, &[id.unwrap_or_default()]).map_err(err_arg)?;
        let def = unsafe { cstr_to_str(definition, "definition")? };
        let ns = if has_num_samples { Some(num_samples) } else { None };
        let (ptw, avg) =
            knn::partial_total_correlation_spectra(&d, k, id, ns, def, p, seed)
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
pub unsafe extern "C" fn nthwise_knn_partial_info_spectra(
    inputs: *const usize,
    n_inputs: usize,
    target: *const usize,
    n_target: usize,
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    k: usize,
    has_num_samples: bool,
    num_samples: usize,
    definition: *const c_char,
    p: f64,
    seed: u64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let inp = unsafe { slice_from_ptr(inputs, n_inputs, "inputs")? };
        let tgt = unsafe { slice_from_ptr(target, n_target, "target")? };
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        check_query(&d, k, p, &[inp, tgt]).map_err(err_arg)?;
        let def = unsafe { cstr_to_str(definition, "definition")? };
        let ns = if has_num_samples { Some(num_samples) } else { None };
        let (ptw, avg) =
            knn::partial_information_spectra(inp, tgt, &d, k, ns, def, p, seed)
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

// =========================================================================
// Temporal: sample entropy & lagged rates
// =========================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_knn_sample_entropy(
    idx: usize,
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    m: usize,
    r: f64,
    normalize_r: bool,
    norm: f64,
    out_val: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_val.is_null() {
            return Err(err_null("out_val"));
        }
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        if m == 0
            || !r.is_finite()
            || r < 0.0
            || norm.is_nan()
            || norm < 1.0
            || idx >= n_vars
            || d.iter().any(|v| !v.is_finite())
        {
            return Err(err_arg(
                "Require valid rows, finite data, m >= 1, r >= 0 and norm >= 1",
            ));
        }
        unsafe { *out_val = knn::sample_entropy(idx, &d, m, r, normalize_r, norm) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_knn_cross_sample_entropy(
    idx_x: usize,
    idx_y: usize,
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    m: usize,
    r: f64,
    norm: f64,
    out_val: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_val.is_null() {
            return Err(err_null("out_val"));
        }
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        if m == 0
            || !r.is_finite()
            || r < 0.0
            || norm.is_nan()
            || norm < 1.0
            || idx_x >= n_vars
            || idx_y >= n_vars
            || d.iter().any(|v| !v.is_finite())
        {
            return Err(err_arg(
                "Require valid rows, finite data, m >= 1, r >= 0 and norm >= 1",
            ));
        }
        unsafe { *out_val = knn::cross_sample_entropy(idx_x, idx_y, &d, m, r, norm) };
        Ok(())
    })
}

macro_rules! knn_rate_fn {
    ($fn_name:ident, $rust_fn:path) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $fn_name(
            idxs: *const usize,
            n_idxs: usize,
            data: *const f64,
            n_vars: usize,
            n_samples: usize,
            k: usize,
            lag: usize,
            p: f64,
            out_avg: *mut f64,
            out_local: *mut f64,
        ) -> nthwise_status_t {
            ffi_try(|| {
                let id = unsafe { slice_from_ptr(idxs, n_idxs, "idxs")? };
                let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
                check_query(&d, k, p, &[id]).map_err(err_arg)?;
                if lag == 0 || k >= n_samples.saturating_sub(lag) {
                    return Err(err_arg("Require lag >= 1 and k < n_samples - lag"));
                }
                let (ptw, avg) = $rust_fn(id, &d, k, lag, p).map_err(err_comp)?;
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

knn_rate_fn!(
    nthwise_knn_differential_entropy_rate,
    knn::differential_entropy_rate
);
knn_rate_fn!(
    nthwise_knn_total_correlation_rate,
    knn::total_correlation_rate
);
knn_rate_fn!(
    nthwise_knn_dual_total_correlation_rate,
    knn::dual_total_correlation_rate
);
knn_rate_fn!(nthwise_knn_s_information_rate, knn::s_information_rate);
knn_rate_fn!(nthwise_knn_o_information_rate, knn::o_information_rate);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_knn_mutual_information_rate(
    idxs_x: *const usize,
    n_x: usize,
    idxs_y: *const usize,
    n_y: usize,
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    k: usize,
    lag: usize,
    p: f64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let ix = unsafe { slice_from_ptr(idxs_x, n_x, "idxs_x")? };
        let iy = unsafe { slice_from_ptr(idxs_y, n_y, "idxs_y")? };
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        check_query(&d, k, p, &[ix, iy]).map_err(err_arg)?;
        if lag == 0 || k >= n_samples.saturating_sub(lag) {
            return Err(err_arg("Require lag >= 1 and k < n_samples - lag"));
        }
        let (ptw, avg) =
            knn::mutual_information_rate(ix, iy, &d, k, lag, p).map_err(err_comp)?;
        if !out_avg.is_null() {
            unsafe { *out_avg = avg };
        }
        if !out_local.is_null() {
            unsafe { copy_array2_rowmajor(out_local, &ptw, "out_local")? };
        }
        Ok(())
    })
}
