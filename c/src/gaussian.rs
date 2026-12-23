//! C99 FFI bindings for `nthwise::gaussian`.

use crate::types::{
    nthwise_csd_result_t, nthwise_decomp_result_t, nthwise_idep_result_t, nthwise_sa_result_t,
};
use crate::{
    array2_from_ptr, check_subset_size, copy_array2_rowmajor, copy_to_out, cstr_to_str, err_arg,
    err_comp, err_null, ffi_try, nthwise_status_t, opt_slice_from_ptr, slice_from_ptr,
};
use ndarray::{ArrayView1, ArrayView2};
use nthwise::gaussian::{self, ContinuousPhiIdOutput, ContinuousPidOutput};
use std::ffi::{c_char, c_void};

unsafe fn opt_cov<'a>(
    cov: *const f64,
    n_vars: usize,
) -> Result<Option<ArrayView2<'a, f64>>, (nthwise_status_t, String)> {
    if cov.is_null() {
        Ok(None)
    } else {
        Ok(Some(unsafe { array2_from_ptr(cov, n_vars, n_vars, "cov")? }))
    }
}

fn check_welch(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    fs: f64,
    nperseg: usize,
    require_full_rank: bool,
) -> Result<(), (nthwise_status_t, String)> {
    let (d, n) = data.dim();
    let m = nperseg.min(n);
    if !fs.is_finite() || fs <= 0.0 || m < 2 {
        return Err(err_arg(
            "Welch estimation needs positive fs and at least two samples per segment",
        ));
    }
    if idxs.is_empty()
        || idxs
            .iter()
            .enumerate()
            .any(|(i, &v)| v >= d || idxs[..i].contains(&v))
    {
        return Err(err_arg("Select distinct, in-range channels"));
    }
    if idxs
        .iter()
        .any(|&r| data.row(r).iter().any(|v| !v.is_finite()))
    {
        return Err(err_arg("Welch estimation requires finite observations"));
    }
    if require_full_rank && 1 + (n - m) / (m - m / 2) < idxs.len() {
        return Err(err_arg(
            "Fewer Welch segments than channels. Reduce nperseg or use more samples",
        ));
    }
    Ok(())
}

// =========================================================================
// Utilities
// =========================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_gaussian_estimate_covariance(
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    out_cov: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let arr = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let c = gaussian::resolve_cov(None, &arr).map_err(err_comp)?;
        unsafe { copy_array2_rowmajor(out_cov, &c, "out_cov") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_gaussian_covariance_to_correlation(
    cov: *const f64,
    n_vars: usize,
    out_corr: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let c = unsafe { array2_from_ptr(cov, n_vars, n_vars, "cov")? };
        let r = gaussian::covariance_to_correlation(&c);
        unsafe { copy_array2_rowmajor(out_corr, &r, "out_corr") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_gaussian_correlation_to_mi(
    cov: *const f64,
    n_vars: usize,
    out_mi: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let c = unsafe { array2_from_ptr(cov, n_vars, n_vars, "cov")? };
        let mi = gaussian::correlation_to_mutual_information(&c);
        unsafe { copy_array2_rowmajor(out_mi, &mi, "out_mi") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_gaussian_copula_transform(
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    out_z: *mut f64,
    out_ranks: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let arr = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let (z, r) = gaussian::copula_transform(&arr);
        if !out_z.is_null() {
            unsafe { copy_array2_rowmajor(out_z, &z, "out_z")? };
        }
        if !out_ranks.is_null() {
            unsafe { copy_array2_rowmajor(out_ranks, &r, "out_ranks")? };
        }
        Ok(())
    })
}

// =========================================================================
// Shannon measures
// =========================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_gaussian_differential_entropy(
    cov: *const f64,
    n_vars: usize,
    idxs: *const usize,
    n_idxs: usize,
    out_val: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_val.is_null() {
            return Err(err_null("out_val"));
        }
        let c = unsafe { array2_from_ptr(cov, n_vars, n_vars, "cov")? };
        let id = unsafe { opt_slice_from_ptr(idxs, n_idxs) };
        unsafe { *out_val = gaussian::differential_entropy(&c, id) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_gaussian_local_differential_entropy(
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    cov: *const f64,
    idxs: *const usize,
    n_idxs: usize,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let c = unsafe { opt_cov(cov, n_vars)? };
        let id = unsafe { opt_slice_from_ptr(idxs, n_idxs) };
        let res = gaussian::local_differential_entropy(&d, c.as_ref(), id).map_err(err_comp)?;
        unsafe { copy_array2_rowmajor(out_local, &res, "out_local") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_gaussian_local_differential_entropy_1d(
    data: *const f64,
    n_samples: usize,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let s = unsafe { slice_from_ptr(data, n_samples, "data")? };
        if s.is_empty() || s.iter().any(|v| !v.is_finite()) {
            return Err(err_arg("Expected a nonempty finite Gaussian sample"));
        }
        let view = ArrayView1::from(s);
        let res = gaussian::local_differential_entropy_1d(&view);
        unsafe { copy_to_out(out_local, res.as_slice().unwrap(), "out_local") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_gaussian_conditional_entropy(
    cov: *const f64,
    n_vars: usize,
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
        let c = unsafe { array2_from_ptr(cov, n_vars, n_vars, "cov")? };
        let ix = unsafe { slice_from_ptr(idxs_x, n_x, "idxs_x")? };
        let iy = unsafe { slice_from_ptr(idxs_y, n_y, "idxs_y")? };
        unsafe { *out_val = gaussian::conditional_entropy(ix, iy, &c) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_gaussian_local_conditional_entropy(
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    cov: *const f64,
    idxs_x: *const usize,
    n_x: usize,
    idxs_y: *const usize,
    n_y: usize,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let c = unsafe { opt_cov(cov, n_vars)? };
        let ix = unsafe { slice_from_ptr(idxs_x, n_x, "idxs_x")? };
        let iy = unsafe { slice_from_ptr(idxs_y, n_y, "idxs_y")? };
        let res =
            gaussian::local_conditional_entropy(ix, iy, &d, c.as_ref()).map_err(err_comp)?;
        unsafe { copy_array2_rowmajor(out_local, &res, "out_local") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_gaussian_mutual_information(
    cov: *const f64,
    n_vars: usize,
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
        let c = unsafe { array2_from_ptr(cov, n_vars, n_vars, "cov")? };
        let ix = unsafe { slice_from_ptr(idxs_x, n_x, "idxs_x")? };
        let iy = unsafe { slice_from_ptr(idxs_y, n_y, "idxs_y")? };
        unsafe { *out_val = gaussian::mutual_information(ix, iy, &c) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_gaussian_local_mutual_information(
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    cov: *const f64,
    idxs_x: *const usize,
    n_x: usize,
    idxs_y: *const usize,
    n_y: usize,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let c = unsafe { opt_cov(cov, n_vars)? };
        let ix = unsafe { slice_from_ptr(idxs_x, n_x, "idxs_x")? };
        let iy = unsafe { slice_from_ptr(idxs_y, n_y, "idxs_y")? };
        let res =
            gaussian::local_mutual_information(ix, iy, &d, c.as_ref()).map_err(err_comp)?;
        unsafe { copy_array2_rowmajor(out_local, &res, "out_local") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_gaussian_conditional_mutual_information(
    cov: *const f64,
    n_vars: usize,
    idxs_x: *const usize,
    n_x: usize,
    idxs_y: *const usize,
    n_y: usize,
    idxs_z: *const usize,
    n_z: usize,
    out_val: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_val.is_null() {
            return Err(err_null("out_val"));
        }
        let c = unsafe { array2_from_ptr(cov, n_vars, n_vars, "cov")? };
        let ix = unsafe { slice_from_ptr(idxs_x, n_x, "idxs_x")? };
        let iy = unsafe { slice_from_ptr(idxs_y, n_y, "idxs_y")? };
        let iz = unsafe { slice_from_ptr(idxs_z, n_z, "idxs_z")? };
        unsafe { *out_val = gaussian::conditional_mutual_information(ix, iy, iz, &c) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_gaussian_local_conditional_mutual_information(
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    cov: *const f64,
    idxs_x: *const usize,
    n_x: usize,
    idxs_y: *const usize,
    n_y: usize,
    idxs_z: *const usize,
    n_z: usize,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let c = unsafe { opt_cov(cov, n_vars)? };
        let ix = unsafe { slice_from_ptr(idxs_x, n_x, "idxs_x")? };
        let iy = unsafe { slice_from_ptr(idxs_y, n_y, "idxs_y")? };
        let iz = unsafe { slice_from_ptr(idxs_z, n_z, "idxs_z")? };
        let res = gaussian::local_conditional_mutual_information(ix, iy, iz, &d, c.as_ref())
            .map_err(err_comp)?;
        unsafe { copy_array2_rowmajor(out_local, &res, "out_local") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_gaussian_kl_divergence(
    cov_posterior: *const f64,
    cov_prior: *const f64,
    n_vars: usize,
    mu_posterior: *const f64,
    mu_prior: *const f64,
    out_val: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_val.is_null() {
            return Err(err_null("out_val"));
        }
        let cp = unsafe { array2_from_ptr(cov_posterior, n_vars, n_vars, "cov_posterior")? };
        let cq = unsafe { array2_from_ptr(cov_prior, n_vars, n_vars, "cov_prior")? };
        let mp = if mu_posterior.is_null() {
            None
        } else {
            Some(ArrayView1::from(unsafe {
                slice_from_ptr(mu_posterior, n_vars, "mu_posterior")?
            }))
        };
        let mq = if mu_prior.is_null() {
            None
        } else {
            Some(ArrayView1::from(unsafe {
                slice_from_ptr(mu_prior, n_vars, "mu_prior")?
            }))
        };
        let val = gaussian::kullback_leibler_divergence(&cp, &cq, mp.as_ref(), mq.as_ref())
            .map_err(err_comp)?;
        unsafe { *out_val = val };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_gaussian_local_kl_divergence(
    cov_posterior: *const f64,
    cov_prior: *const f64,
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let cp = unsafe { array2_from_ptr(cov_posterior, n_vars, n_vars, "cov_posterior")? };
        let cq = unsafe { array2_from_ptr(cov_prior, n_vars, n_vars, "cov_prior")? };
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let res =
            gaussian::local_kullback_leibler_divergence(&cp, &cq, &d).map_err(err_comp)?;
        unsafe { copy_array2_rowmajor(out_local, &res, "out_local") }
    })
}

// =========================================================================
// Multivariate MI (avg & local)
// =========================================================================

macro_rules! gauss_cov_measure {
    ($fn_name:ident, $rust_fn:path) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $fn_name(
            cov: *const f64,
            n_vars: usize,
            idxs: *const usize,
            n_idxs: usize,
            out_val: *mut f64,
        ) -> nthwise_status_t {
            ffi_try(|| {
                if out_val.is_null() {
                    return Err(err_null("out_val"));
                }
                let c = unsafe { array2_from_ptr(cov, n_vars, n_vars, "cov")? };
                let id = unsafe { opt_slice_from_ptr(idxs, n_idxs) };
                unsafe { *out_val = $rust_fn(&c, id) };
                Ok(())
            })
        }
    };
}

macro_rules! gauss_local_measure {
    ($fn_name:ident, $rust_fn:path) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $fn_name(
            data: *const f64,
            n_vars: usize,
            n_samples: usize,
            cov: *const f64,
            idxs: *const usize,
            n_idxs: usize,
            out_local: *mut f64,
        ) -> nthwise_status_t {
            ffi_try(|| {
                let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
                let c = unsafe { opt_cov(cov, n_vars)? };
                let id = unsafe { opt_slice_from_ptr(idxs, n_idxs) };
                let res = $rust_fn(&d, c.as_ref(), id).map_err(err_comp)?;
                unsafe { copy_array2_rowmajor(out_local, &res, "out_local") }
            })
        }
    };
}

gauss_cov_measure!(nthwise_gaussian_total_correlation, gaussian::total_correlation);
gauss_local_measure!(nthwise_gaussian_local_total_correlation, gaussian::local_total_correlation);
gauss_cov_measure!(nthwise_gaussian_s_information, gaussian::s_information);
gauss_local_measure!(nthwise_gaussian_local_s_information, gaussian::local_s_information);
gauss_cov_measure!(nthwise_gaussian_dual_total_correlation, gaussian::dual_total_correlation);
gauss_local_measure!(nthwise_gaussian_local_dual_total_correlation, gaussian::local_dual_total_correlation);
gauss_cov_measure!(nthwise_gaussian_o_information, gaussian::o_information);
gauss_local_measure!(nthwise_gaussian_local_o_information, gaussian::local_o_information);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_gaussian_neg_o_information(
    cov: *const f64,
    n_vars: usize,
    idxs: *const usize,
    n_idxs: usize,
    out_val: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_val.is_null() {
            return Err(err_null("out_val"));
        }
        let c = unsafe { array2_from_ptr(cov, n_vars, n_vars, "cov")? };
        let id = unsafe { opt_slice_from_ptr(idxs, n_idxs) };
        unsafe { *out_val = -gaussian::o_information(&c, id) };
        Ok(())
    })
}
gauss_cov_measure!(nthwise_gaussian_description_complexity, gaussian::description_complexity);
gauss_local_measure!(nthwise_gaussian_local_description_complexity, gaussian::local_description_complexity);
gauss_local_measure!(nthwise_gaussian_local_co_information, gaussian::local_co_information);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_gaussian_co_information(
    cov: *const f64,
    n_vars: usize,
    idxs: *const usize,
    n_idxs: usize,
    out_val: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_val.is_null() {
            return Err(err_null("out_val"));
        }
        let c = unsafe { array2_from_ptr(cov, n_vars, n_vars, "cov")? };
        let id = unsafe { opt_slice_from_ptr(idxs, n_idxs) };
        check_subset_size(id.map_or(n_vars, <[usize]>::len)).map_err(err_arg)?;
        unsafe { *out_val = gaussian::co_information(&c, id) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_gaussian_delta_k(
    k: i64,
    cov: *const f64,
    n_vars: usize,
    idxs: *const usize,
    n_idxs: usize,
    out_val: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_val.is_null() {
            return Err(err_null("out_val"));
        }
        let c = unsafe { array2_from_ptr(cov, n_vars, n_vars, "cov")? };
        let id = unsafe { opt_slice_from_ptr(idxs, n_idxs) };
        unsafe { *out_val = gaussian::delta_k(k, &c, id) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_gaussian_local_delta_k(
    k: i64,
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    cov: *const f64,
    idxs: *const usize,
    n_idxs: usize,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let c = unsafe { opt_cov(cov, n_vars)? };
        let id = unsafe { opt_slice_from_ptr(idxs, n_idxs) };
        let res = gaussian::local_delta_k(k, &d, c.as_ref(), id).map_err(err_comp)?;
        unsafe { copy_array2_rowmajor(out_local, &res, "out_local") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_gaussian_tse_complexity(
    cov: *const f64,
    n_vars: usize,
    num_samples: usize,
    seed: u64,
    out_val: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_val.is_null() {
            return Err(err_null("out_val"));
        }
        let c = unsafe { array2_from_ptr(cov, n_vars, n_vars, "cov")? };
        unsafe { *out_val = gaussian::tse_complexity(num_samples, &c, seed) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_gaussian_connected_information(
    cov: *const f64,
    n_vars: usize,
    idxs: *const usize,
    n_idxs: usize,
    has_max_order: bool,
    maximum_order: usize,
    out_vals: *mut f64,
    out_len: *mut usize,
) -> nthwise_status_t {
    ffi_try(|| {
        let c = unsafe { array2_from_ptr(cov, n_vars, n_vars, "cov")? };
        let id = unsafe { opt_slice_from_ptr(idxs, n_idxs) };
        let mo = if has_max_order {
            Some(maximum_order)
        } else {
            None
        };
        let res = gaussian::connected_information(&c, id, mo).map_err(err_comp)?;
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
pub unsafe extern "C" fn nthwise_gaussian_ped(
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    inputs: *const usize,
    n_inputs: usize,
    cov: *const f64,
    out_res: *mut *mut nthwise_decomp_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let c = unsafe { opt_cov(cov, n_vars)? };
        let inp = unsafe { opt_slice_from_ptr(inputs, n_inputs) };
        let (ptw, avg) =
            gaussian::partial_entropy_decomposition(&d, inp, c.as_ref()).map_err(err_comp)?;
        let res = nthwise_decomp_result_t::from_single_continuous(ptw, avg);
        unsafe { *out_res = Box::into_raw(Box::new(res)) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_gaussian_pid(
    inputs: *const usize,
    n_inputs: usize,
    target: *const usize,
    n_target: usize,
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    cov: *const f64,
    redundancy_function: *const c_char,
    out_res: *mut *mut nthwise_decomp_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let inp = unsafe { slice_from_ptr(inputs, n_inputs, "inputs")? };
        let tgt = unsafe { slice_from_ptr(target, n_target, "target")? };
        let d = if data.is_null() {
            None
        } else {
            Some(unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? })
        };
        let c = unsafe { opt_cov(cov, n_vars)? };
        let rf = unsafe { cstr_to_str(redundancy_function, "redundancy_function")? };
        let out = gaussian::partial_information_decomposition(inp, tgt, d.as_ref(), c.as_ref(), rf)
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
pub unsafe extern "C" fn nthwise_gaussian_phiid(
    inputs: *const usize,
    n_inputs: usize,
    target: *const usize,
    n_target: usize,
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    cov: *const f64,
    redundancy_function: *const c_char,
    out_res: *mut *mut nthwise_decomp_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let inp = unsafe { slice_from_ptr(inputs, n_inputs, "inputs")? };
        let tgt = unsafe { slice_from_ptr(target, n_target, "target")? };
        let d = if data.is_null() {
            None
        } else {
            Some(unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? })
        };
        let c = unsafe { opt_cov(cov, n_vars)? };
        let rf = unsafe { cstr_to_str(redundancy_function, "redundancy_function")? };
        let out =
            gaussian::integrated_information_decomposition(inp, tgt, d.as_ref(), c.as_ref(), rf)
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
pub unsafe extern "C" fn nthwise_gaussian_gid(
    inputs: *const usize,
    n_inputs: usize,
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    cov_posterior: *const f64,
    cov_prior: *const f64,
    out_res: *mut *mut nthwise_decomp_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let inp = unsafe { slice_from_ptr(inputs, n_inputs, "inputs")? };
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let cp = unsafe { array2_from_ptr(cov_posterior, n_vars, n_vars, "cov_posterior")? };
        let cq = unsafe { array2_from_ptr(cov_prior, n_vars, n_vars, "cov_prior")? };
        let (ptw, avg) =
            gaussian::generalized_information_decomposition(inp, &d, &cp, &cq).map_err(err_comp)?;
        let res = nthwise_decomp_result_t::from_single_continuous(ptw, avg);
        unsafe { *out_res = Box::into_raw(Box::new(res)) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_gaussian_idep_pid(
    input_0: *const usize,
    n_input_0: usize,
    input_1: *const usize,
    n_input_1: usize,
    target: *const usize,
    n_target: usize,
    cov: *const f64,
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    out_res: *mut nthwise_idep_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let i0 = unsafe { slice_from_ptr(input_0, n_input_0, "input_0")? };
        let i1 = unsafe { slice_from_ptr(input_1, n_input_1, "input_1")? };
        let tgt = unsafe { slice_from_ptr(target, n_target, "target")? };
        let c = unsafe { opt_cov(cov, n_vars)? };
        let d = if data.is_null() {
            None
        } else {
            Some(unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? })
        };
        let res = gaussian::idep_partial_information_decomposition(
            i0,
            i1,
            tgt,
            c.as_ref(),
            d.as_ref(),
        )
        .map_err(err_comp)?;
        unsafe { *out_res = res.into() };
        Ok(())
    })
}

// =========================================================================
// Alpha-synergy & Spectra
// =========================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_gaussian_alpha_synergistic_entropy(
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    cov: *const f64,
    idxs: *const usize,
    n_idxs: usize,
    alpha: usize,
    has_num_samples: bool,
    num_samples: usize,
    definition: *const c_char,
    seed: u64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let c = unsafe { opt_cov(cov, n_vars)? };
        let id = unsafe { opt_slice_from_ptr(idxs, n_idxs) };
        let def = unsafe { cstr_to_str(definition, "definition")? };
        let ns = if has_num_samples { Some(num_samples) } else { None };
        let (ptw, avg) =
            gaussian::alpha_synergistic_entropy(&d, c.as_ref(), id, alpha, ns, def, seed)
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
pub unsafe extern "C" fn nthwise_gaussian_partial_entropy_spectra(
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    cov: *const f64,
    idxs: *const usize,
    n_idxs: usize,
    has_num_samples: bool,
    num_samples: usize,
    definition: *const c_char,
    seed: u64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let c = unsafe { opt_cov(cov, n_vars)? };
        let id = unsafe { opt_slice_from_ptr(idxs, n_idxs) };
        let def = unsafe { cstr_to_str(definition, "definition")? };
        let ns = if has_num_samples { Some(num_samples) } else { None };
        let (ptw, avg) = gaussian::partial_entropy_spectra(&d, c.as_ref(), id, ns, def, seed)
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
pub unsafe extern "C" fn nthwise_gaussian_partial_kl_spectra(
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    cov_posterior: *const f64,
    cov_prior: *const f64,
    idxs: *const usize,
    n_idxs: usize,
    has_num_samples: bool,
    num_samples: usize,
    definition: *const c_char,
    seed: u64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let cp = unsafe { array2_from_ptr(cov_posterior, n_vars, n_vars, "cov_posterior")? };
        let cq = unsafe { array2_from_ptr(cov_prior, n_vars, n_vars, "cov_prior")? };
        let id = unsafe { opt_slice_from_ptr(idxs, n_idxs) };
        let def = unsafe { cstr_to_str(definition, "definition")? };
        let ns = if has_num_samples { Some(num_samples) } else { None };
        let (ptw, avg) =
            gaussian::partial_kullback_leibler_spectra(&d, &cp, &cq, id, ns, def, seed)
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
pub unsafe extern "C" fn nthwise_gaussian_partial_tc_spectra(
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    cov: *const f64,
    idxs: *const usize,
    n_idxs: usize,
    has_num_samples: bool,
    num_samples: usize,
    definition: *const c_char,
    seed: u64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let c = unsafe { opt_cov(cov, n_vars)? };
        let id = unsafe { opt_slice_from_ptr(idxs, n_idxs) };
        let def = unsafe { cstr_to_str(definition, "definition")? };
        let ns = if has_num_samples { Some(num_samples) } else { None };
        let (ptw, avg) =
            gaussian::partial_total_correlation_spectra(&d, c.as_ref(), id, ns, def, seed)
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
pub unsafe extern "C" fn nthwise_gaussian_partial_info_spectra(
    inputs: *const usize,
    n_inputs: usize,
    target: *const usize,
    n_target: usize,
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    cov: *const f64,
    has_num_samples: bool,
    num_samples: usize,
    definition: *const c_char,
    seed: u64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let inp = unsafe { slice_from_ptr(inputs, n_inputs, "inputs")? };
        let tgt = unsafe { slice_from_ptr(target, n_target, "target")? };
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let c = unsafe { opt_cov(cov, n_vars)? };
        let def = unsafe { cstr_to_str(definition, "definition")? };
        let ns = if has_num_samples { Some(num_samples) } else { None };
        let (ptw, avg) =
            gaussian::partial_information_spectra(inp, tgt, &d, c.as_ref(), ns, def, seed)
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
// Spectral / Temporal rates
// =========================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_gaussian_fftfreqs_hz(
    nperseg: usize,
    fs: f64,
    out_freqs: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if nperseg == 0 || !fs.is_finite() || fs <= 0.0 {
            return Err(err_arg(
                "Use a positive FFT length and a positive finite sampling frequency",
            ));
        }
        let freqs = gaussian::fftfreqs_hz(nperseg, fs);
        unsafe { copy_to_out(out_freqs, &freqs, "out_freqs") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_gaussian_construct_csd_tensor(
    idxs: *const usize,
    n_idxs: usize,
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    fs: f64,
    nperseg: usize,
    out_res: *mut *mut nthwise_csd_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let id = unsafe { slice_from_ptr(idxs, n_idxs, "idxs")? };
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        check_welch(id, &d, fs, nperseg, false)?;
        let (s, omega) = gaussian::construct_csd_tensor(id, &d, fs, nperseg);
        if s.iter().any(|v| !v.is_finite()) {
            return Err(err_comp(
                "Welch density needs finite data and representable spectral power",
            ));
        }
        unsafe {
            *out_res = Box::into_raw(Box::new(nthwise_csd_result_t { tensor: s, omega }));
        }
        Ok(())
    })
}

macro_rules! gauss_rate_fn {
    ($fn_name:ident, $rust_fn:path) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $fn_name(
            idxs: *const usize,
            n_idxs: usize,
            data: *const f64,
            n_vars: usize,
            n_samples: usize,
            fs: f64,
            nperseg: usize,
            out_avg: *mut f64,
            out_spectral: *mut f64,
            out_n_freqs: *mut usize,
        ) -> nthwise_status_t {
            ffi_try(|| {
                let id = unsafe { slice_from_ptr(idxs, n_idxs, "idxs")? };
                let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
                check_welch(id, &d, fs, nperseg, true)?;
                let (ptw, avg) = $rust_fn(id, &d, fs, nperseg);
                if !avg.is_finite() {
                    return Err(err_comp(
                        "Gaussian rates require finite data and full-rank spectral matrices",
                    ));
                }
                if !out_avg.is_null() {
                    unsafe { *out_avg = avg };
                }
                if !out_n_freqs.is_null() {
                    unsafe { *out_n_freqs = ptw.len() };
                }
                if !out_spectral.is_null() {
                    unsafe { copy_to_out(out_spectral, &ptw, "out_spectral")? };
                }
                Ok(())
            })
        }
    };
}

gauss_rate_fn!(
    nthwise_gaussian_differential_entropy_rate,
    gaussian::differential_entropy_rate
);
gauss_rate_fn!(
    nthwise_gaussian_total_correlation_rate,
    gaussian::total_correlation_rate
);
gauss_rate_fn!(
    nthwise_gaussian_s_information_rate,
    gaussian::s_information_rate
);
gauss_rate_fn!(
    nthwise_gaussian_dual_total_correlation_rate,
    gaussian::dual_total_correlation_rate
);
gauss_rate_fn!(
    nthwise_gaussian_o_information_rate,
    gaussian::o_information_rate
);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_gaussian_mutual_information_rate(
    idxs_x: *const usize,
    n_x: usize,
    idxs_y: *const usize,
    n_y: usize,
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    fs: f64,
    nperseg: usize,
    out_avg: *mut f64,
    out_spectral: *mut f64,
    out_n_freqs: *mut usize,
) -> nthwise_status_t {
    ffi_try(|| {
        let ix = unsafe { slice_from_ptr(idxs_x, n_x, "idxs_x")? };
        let iy = unsafe { slice_from_ptr(idxs_y, n_y, "idxs_y")? };
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let both = [ix, iy].concat();
        check_welch(&both, &d, fs, nperseg, true)?;
        let (ptw, avg) = gaussian::mutual_information_rate(ix, iy, &d, fs, nperseg);
        if !avg.is_finite() {
            return Err(err_comp(
                "Gaussian rates require finite data and full-rank spectral matrices",
            ));
        }
        if !out_avg.is_null() {
            unsafe { *out_avg = avg };
        }
        if !out_n_freqs.is_null() {
            unsafe { *out_n_freqs = ptw.len() };
        }
        if !out_spectral.is_null() {
            unsafe { copy_to_out(out_spectral, &ptw, "out_spectral")? };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_gaussian_k_wms_rate(
    idxs: *const usize,
    n_idxs: usize,
    k: i64,
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    fs: f64,
    nperseg: usize,
    out_avg: *mut f64,
    out_spectral: *mut f64,
    out_n_freqs: *mut usize,
) -> nthwise_status_t {
    ffi_try(|| {
        let id = unsafe { slice_from_ptr(idxs, n_idxs, "idxs")? };
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        check_welch(id, &d, fs, nperseg, true)?;
        let (ptw, avg) = gaussian::k_wms_rate(id, k, &d, fs, nperseg);
        if !avg.is_finite() {
            return Err(err_comp(
                "Gaussian rates require finite data and full-rank spectral matrices",
            ));
        }
        if !out_avg.is_null() {
            unsafe { *out_avg = avg };
        }
        if !out_n_freqs.is_null() {
            unsafe { *out_n_freqs = ptw.len() };
        }
        if !out_spectral.is_null() {
            unsafe { copy_to_out(out_spectral, &ptw, "out_spectral")? };
        }
        Ok(())
    })
}

// =========================================================================
// Optimization: MaxEnt covariance, Irreducible synergy, Simulated annealing
// =========================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_gaussian_maxent_covariance(
    cov: *const f64,
    n_vars: usize,
    constraints_flat: *const usize,
    constraint_lens: *const usize,
    n_constraints: usize,
    has_order: bool,
    order: usize,
    max_iters: usize,
    tol: f64,
    out_cov: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let c = unsafe { array2_from_ptr(cov, n_vars, n_vars, "cov")? };
        let constraints: Option<Vec<Vec<usize>>> =
            if !constraint_lens.is_null() && n_constraints > 0 {
                let lens =
                    unsafe { slice_from_ptr(constraint_lens, n_constraints, "constraint_lens")? };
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
        let res = gaussian::constrained_maximum_entropy_covariance(
            &c,
            constraints.as_deref(),
            ord,
            max_iters,
            tol,
        )
        .map_err(err_comp)?;
        unsafe { copy_array2_rowmajor(out_cov, &res, "out_cov") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_gaussian_irreducible_synergy(
    cov: *const f64,
    n_vars: usize,
    inputs: *const usize,
    n_inputs: usize,
    out_flag: *mut bool,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_flag.is_null() {
            return Err(err_null("out_flag"));
        }
        let c = unsafe { array2_from_ptr(cov, n_vars, n_vars, "cov")? };
        let inp = unsafe { slice_from_ptr(inputs, n_inputs, "inputs")? };
        let flag = gaussian::irreducible_synergy(&c, inp).map_err(err_comp)?;
        unsafe { *out_flag = flag };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_gaussian_simulated_annealing(
    cov: *const f64,
    n_vars: usize,
    objective: *const c_char,
    size: usize,
    temperature: f64,
    cooling_rate: f64,
    min_temperature: f64,
    iters_per_temperature: usize,
    convergence_window: usize,
    convergence_threshold: f64,
    seed: u64,
    out_res: *mut *mut nthwise_sa_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let c = unsafe { array2_from_ptr(cov, n_vars, n_vars, "cov")? };
        let obj = unsafe { cstr_to_str(objective, "objective")? }.to_string();
        let (best_set, best_val, trace) = gaussian::simulated_annealing_with_fn(
            &c,
            |cov_m, idxs| match obj.as_str() {
                "neg_o_information" => Ok(-gaussian::o_information(cov_m, Some(idxs))),
                "o_information" => Ok(gaussian::o_information(cov_m, Some(idxs))),
                "total_correlation" => Ok(gaussian::total_correlation(cov_m, Some(idxs))),
                "dual_total_correlation" => Ok(gaussian::dual_total_correlation(cov_m, Some(idxs))),
                "s_information" => Ok(gaussian::s_information(cov_m, Some(idxs))),
                _ => Err(format!("Unknown builtin objective: {obj}")),
            },
            size,
            temperature,
            cooling_rate,
            min_temperature,
            iters_per_temperature,
            convergence_window,
            convergence_threshold,
            seed,
        )
        .map_err(err_comp)?;
        unsafe {
            *out_res = Box::into_raw(Box::new(nthwise_sa_result_t {
                best_set,
                best_val,
                trace,
            }));
        }
        Ok(())
    })
}

pub type nthwise_sa_callback_t =
    extern "C" fn(idxs: *const usize, n_idxs: usize, user_data: *mut c_void) -> f64;

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_gaussian_simulated_annealing_callback(
    cov: *const f64,
    n_vars: usize,
    callback: Option<nthwise_sa_callback_t>,
    user_data: *mut c_void,
    size: usize,
    temperature: f64,
    cooling_rate: f64,
    min_temperature: f64,
    iters_per_temperature: usize,
    convergence_window: usize,
    convergence_threshold: f64,
    seed: u64,
    out_res: *mut *mut nthwise_sa_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let cb = callback.ok_or_else(|| err_null("callback"))?;
        let c = unsafe { array2_from_ptr(cov, n_vars, n_vars, "cov")? };
        let (best_set, best_val, trace) = gaussian::simulated_annealing_with_fn(
            &c,
            |_, idxs| {
                let v = cb(idxs.as_ptr(), idxs.len(), user_data);
                if v.is_finite() {
                    Ok(v)
                } else {
                    Err("Simulated annealing callback returned non-finite value".into())
                }
            },
            size,
            temperature,
            cooling_rate,
            min_temperature,
            iters_per_temperature,
            convergence_window,
            convergence_threshold,
            seed,
        )
        .map_err(err_comp)?;
        unsafe {
            *out_res = Box::into_raw(Box::new(nthwise_sa_result_t {
                best_set,
                best_val,
                trace,
            }));
        }
        Ok(())
    })
}
