//! C99 FFI bindings for `nthwise::neural`.
//!
//! Note: Matching `nthwise::neural` in Rust and Python, neural data matrices
//! have shape `(n_samples, n_vars)` in row-major order.

use crate::types::{
    nthwise_decomp_result_t, nthwise_flow_config_t, nthwise_flow_t,
    nthwise_higher_order_result_t, nthwise_idep_result_t, nthwise_train_config_t,
};
use crate::{
    array2_from_ptr, check_subset_size, copy_array2_rowmajor, copy_to_out, cstr_to_str, err_arg,
    err_comp, err_null, ffi_try, nthwise_status_t, opt_slice_from_ptr, slice_from_ptr,
};
use ndarray::ArrayView2;
use nthwise::gaussian::{ContinuousPhiIdOutput, ContinuousPidOutput};
use nthwise::neural::{self, FlowConfig, NormalizingFlow, TrainConfig};
use std::ffi::c_char;

fn resolve_flow_cfg(ptr: *const nthwise_flow_config_t) -> Result<FlowConfig, (nthwise_status_t, String)> {
    let cfg = if ptr.is_null() {
        FlowConfig::default()
    } else {
        unsafe { *ptr }.into()
    };
    if cfg.hidden_features == 0 || cfg.dropout_probability != 0.0 {
        return Err(err_arg(
            "Use positive hidden_features and dropout_probability=0. Flow dropout is unsupported",
        ));
    }
    Ok(cfg)
}

fn resolve_train_cfg(ptr: *const nthwise_train_config_t) -> Result<TrainConfig, (nthwise_status_t, String)> {
    let cfg = if ptr.is_null() {
        TrainConfig::default()
    } else {
        unsafe { *ptr }.into()
    };
    if cfg.batch_size == 0
        || !cfg.lr.is_finite()
        || cfg.lr < 0.0
        || !cfg.weight_decay.is_finite()
        || cfg.weight_decay < 0.0
        || !cfg.convergence_threshold.is_finite()
        || cfg.convergence_threshold < 0.0
        || !(0.0..=1.0).contains(&cfg.alpha)
    {
        return Err(err_arg("Invalid flow training parameters"));
    }
    Ok(cfg)
}

fn check_columns_opt(
    data: &ArrayView2<f64>,
    eval: Option<&ArrayView2<f64>>,
    groups: &[&[usize]],
    require_first_nonempty: bool,
) -> Result<(), (nthwise_status_t, String)> {
    let d = data.ncols();
    if data.nrows() == 0 || data.iter().any(|v| !v.is_finite()) {
        return Err(err_arg("Flows require nonempty, finite training data"));
    }
    if let Some(xa) = eval {
        if xa.nrows() == 0 || xa.ncols() != d || xa.iter().any(|v| !v.is_finite()) {
            return Err(err_arg(
                "Flows require nonempty, finite evaluation data matching training columns",
            ));
        }
    }
    let mut seen = vec![false; d];
    for group in groups {
        for &i in *group {
            if i >= d || seen[i] {
                return Err(err_arg("Select distinct, in-range flow columns"));
            }
            seen[i] = true;
        }
    }
    if d == 0 || (require_first_nonempty && groups.first().is_some_and(|s| s.is_empty())) {
        return Err(err_arg(
            "Select variables and supply matching training and evaluation columns",
        ));
    }
    Ok(())
}

unsafe fn opt_test_data<'a>(
    data_test: *const f64,
    n_test: usize,
    n_vars: usize,
) -> Result<Option<ArrayView2<'a, f64>>, (nthwise_status_t, String)> {
    if data_test.is_null() {
        Ok(None)
    } else {
        Ok(Some(unsafe {
            array2_from_ptr(data_test, n_test, n_vars, "data_test")?
        }))
    }
}

// =========================================================================
// NormalizingFlow lifecycle
// =========================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_flow_new(
    dim: usize,
    dim_context: usize,
    flow_cfg: *const nthwise_flow_config_t,
    out_flow: *mut *mut nthwise_flow_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_flow.is_null() {
            return Err(err_null("out_flow"));
        }
        if dim == 0 {
            return Err(err_arg("dim must be positive"));
        }
        let cfg = resolve_flow_cfg(flow_cfg)?;
        let flow = NormalizingFlow::new(dim, dim_context, &cfg);
        unsafe { *out_flow = Box::into_raw(Box::new(nthwise_flow_t { inner: flow })) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_flow_free(flow: *mut nthwise_flow_t) {
    if !flow.is_null() {
        unsafe { drop(Box::from_raw(flow)) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_flow_dim(flow: *const nthwise_flow_t) -> usize {
    if flow.is_null() {
        return 0;
    }
    unsafe { (*flow).inner.dim }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_flow_dim_context(flow: *const nthwise_flow_t) -> usize {
    if flow.is_null() {
        return 0;
    }
    unsafe { (*flow).inner.dim_context }
}

fn check_flow_io(
    flow: &NormalizingFlow,
    data: &ArrayView2<f64>,
    ctx: Option<&ArrayView2<f64>>,
) -> Result<(), (nthwise_status_t, String)> {
    if data.nrows() == 0 || data.ncols() != flow.dim || data.iter().any(|v| !v.is_finite()) {
        return Err(err_arg(format!(
            "Expected nonempty finite data with {} columns",
            flow.dim
        )));
    }
    match ctx {
        None if flow.dim_context == 0 => Ok(()),
        Some(c) if c.dim() == (data.nrows(), flow.dim_context) && c.iter().all(|v| v.is_finite()) => {
            Ok(())
        }
        _ => Err(err_arg(format!(
            "Expected finite context of shape ({}, {})",
            data.nrows(),
            flow.dim_context
        ))),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_flow_fit(
    flow: *mut nthwise_flow_t,
    data: *const f64,
    n_samples: usize,
    context: *const f64,
    train_cfg: *const nthwise_train_config_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if flow.is_null() {
            return Err(err_null("flow"));
        }
        let f = unsafe { &mut (*flow).inner };
        let d = unsafe { array2_from_ptr(data, n_samples, f.dim, "data")? };
        let c = if context.is_null() {
            None
        } else {
            Some(unsafe { array2_from_ptr(context, n_samples, f.dim_context, "context")? })
        };
        check_flow_io(f, &d, c.as_ref())?;
        let tc = resolve_train_cfg(train_cfg)?;
        f.train(&d, c.as_ref(), &tc);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_flow_log_prob(
    flow: *const nthwise_flow_t,
    data: *const f64,
    n_samples: usize,
    context: *const f64,
    out_log_prob: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if flow.is_null() {
            return Err(err_null("flow"));
        }
        let f = unsafe { &(*flow).inner };
        let d = unsafe { array2_from_ptr(data, n_samples, f.dim, "data")? };
        let c = if context.is_null() {
            None
        } else {
            Some(unsafe { array2_from_ptr(context, n_samples, f.dim_context, "context")? })
        };
        check_flow_io(f, &d, c.as_ref())?;
        let lp = f.log_prob(&d, c.as_ref());
        unsafe { copy_to_out(out_log_prob, lp.as_slice().unwrap(), "out_log_prob") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_flow_evaluate(
    flow: *const nthwise_flow_t,
    data: *const f64,
    n_samples: usize,
    context: *const f64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if flow.is_null() {
            return Err(err_null("flow"));
        }
        let f = unsafe { &(*flow).inner };
        let d = unsafe { array2_from_ptr(data, n_samples, f.dim, "data")? };
        let c = if context.is_null() {
            None
        } else {
            Some(unsafe { array2_from_ptr(context, n_samples, f.dim_context, "context")? })
        };
        check_flow_io(f, &d, c.as_ref())?;
        let (ptw, avg) = f.evaluate(&d, c.as_ref());
        if !out_avg.is_null() {
            unsafe { *out_avg = avg };
        }
        if !out_local.is_null() {
            unsafe { copy_to_out(out_local, ptw.as_slice().unwrap(), "out_local")? };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_flow_sample(
    flow: *const nthwise_flow_t,
    n_samples: usize,
    context: *const f64,
    seed: u64,
    out_samples: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if flow.is_null() {
            return Err(err_null("flow"));
        }
        let f = unsafe { &(*flow).inner };
        let c = if context.is_null() {
            if f.dim_context != 0 {
                return Err(err_arg(format!(
                    "Expected finite context of shape ({n_samples}, {})",
                    f.dim_context
                )));
            }
            None
        } else {
            let cv = unsafe { array2_from_ptr(context, n_samples, f.dim_context, "context")? };
            if cv.iter().any(|v| !v.is_finite()) {
                return Err(err_arg("Context must be finite"));
            }
            Some(cv)
        };
        let samples = f.sample(n_samples, c.as_ref(), seed);
        unsafe { copy_array2_rowmajor(out_samples, &samples, "out_samples") }
    })
}

// =========================================================================
// Shannon & Multivariate MI
// =========================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_neural_differential_entropy(
    idxs: *const usize,
    n_idxs: usize,
    data: *const f64,
    n_samples: usize,
    n_vars: usize,
    data_test: *const f64,
    n_test: usize,
    flow_cfg: *const nthwise_flow_config_t,
    train_cfg: *const nthwise_train_config_t,
    out_avg: *mut f64,
    out_local: *mut f64,
    out_flow: *mut *mut nthwise_flow_t,
) -> nthwise_status_t {
    ffi_try(|| {
        let id = unsafe { slice_from_ptr(idxs, n_idxs, "idxs")? };
        let d = unsafe { array2_from_ptr(data, n_samples, n_vars, "data")? };
        let dt = unsafe { opt_test_data(data_test, n_test, n_vars)? };
        check_columns_opt(&d, dt.as_ref(), &[id], true)?;
        let fc = resolve_flow_cfg(flow_cfg)?;
        let tc = resolve_train_cfg(train_cfg)?;
        let (ptw, avg, flow) = neural::differential_entropy(id, &d, dt.as_ref(), &fc, &tc);
        if !out_avg.is_null() {
            unsafe { *out_avg = avg };
        }
        if !out_local.is_null() {
            unsafe { copy_to_out(out_local, ptw.as_slice().unwrap(), "out_local")? };
        }
        if !out_flow.is_null() {
            unsafe { *out_flow = Box::into_raw(Box::new(nthwise_flow_t { inner: flow })) };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_neural_conditional_entropy(
    idxs_x: *const usize,
    n_x: usize,
    idxs_y: *const usize,
    n_y: usize,
    data: *const f64,
    n_samples: usize,
    n_vars: usize,
    data_test: *const f64,
    n_test: usize,
    flow_cfg: *const nthwise_flow_config_t,
    train_cfg: *const nthwise_train_config_t,
    out_avg: *mut f64,
    out_local: *mut f64,
    out_flow: *mut *mut nthwise_flow_t,
) -> nthwise_status_t {
    ffi_try(|| {
        let ix = unsafe { slice_from_ptr(idxs_x, n_x, "idxs_x")? };
        let iy = unsafe { slice_from_ptr(idxs_y, n_y, "idxs_y")? };
        let d = unsafe { array2_from_ptr(data, n_samples, n_vars, "data")? };
        let dt = unsafe { opt_test_data(data_test, n_test, n_vars)? };
        check_columns_opt(&d, dt.as_ref(), &[ix, iy], true)?;
        let fc = resolve_flow_cfg(flow_cfg)?;
        let tc = resolve_train_cfg(train_cfg)?;
        let (ptw, avg, flow) = neural::conditional_entropy(ix, iy, &d, dt.as_ref(), &fc, &tc);
        if !out_avg.is_null() {
            unsafe { *out_avg = avg };
        }
        if !out_local.is_null() {
            unsafe { copy_to_out(out_local, ptw.as_slice().unwrap(), "out_local")? };
        }
        if !out_flow.is_null() {
            unsafe { *out_flow = Box::into_raw(Box::new(nthwise_flow_t { inner: flow })) };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_neural_mutual_information(
    idxs_x: *const usize,
    n_x: usize,
    idxs_y: *const usize,
    n_y: usize,
    data: *const f64,
    n_samples: usize,
    n_vars: usize,
    data_test: *const f64,
    n_test: usize,
    flow_cfg: *const nthwise_flow_config_t,
    train_cfg: *const nthwise_train_config_t,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let ix = unsafe { slice_from_ptr(idxs_x, n_x, "idxs_x")? };
        let iy = unsafe { slice_from_ptr(idxs_y, n_y, "idxs_y")? };
        let d = unsafe { array2_from_ptr(data, n_samples, n_vars, "data")? };
        let dt = unsafe { opt_test_data(data_test, n_test, n_vars)? };
        check_columns_opt(&d, dt.as_ref(), &[ix, iy], false)?;
        let fc = resolve_flow_cfg(flow_cfg)?;
        let tc = resolve_train_cfg(train_cfg)?;
        let (ptw, avg) = neural::mutual_information(ix, iy, &d, dt.as_ref(), &fc, &tc);
        if !out_avg.is_null() {
            unsafe { *out_avg = avg };
        }
        if !out_local.is_null() {
            unsafe { copy_to_out(out_local, ptw.as_slice().unwrap(), "out_local")? };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_neural_conditional_mutual_information(
    idxs_x: *const usize,
    n_x: usize,
    idxs_y: *const usize,
    n_y: usize,
    idxs_z: *const usize,
    n_z: usize,
    data: *const f64,
    n_samples: usize,
    n_vars: usize,
    data_test: *const f64,
    n_test: usize,
    flow_cfg: *const nthwise_flow_config_t,
    train_cfg: *const nthwise_train_config_t,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let ix = unsafe { slice_from_ptr(idxs_x, n_x, "idxs_x")? };
        let iy = unsafe { slice_from_ptr(idxs_y, n_y, "idxs_y")? };
        let iz = unsafe { slice_from_ptr(idxs_z, n_z, "idxs_z")? };
        let d = unsafe { array2_from_ptr(data, n_samples, n_vars, "data")? };
        let dt = unsafe { opt_test_data(data_test, n_test, n_vars)? };
        check_columns_opt(&d, dt.as_ref(), &[ix, iy, iz], false)?;
        let fc = resolve_flow_cfg(flow_cfg)?;
        let tc = resolve_train_cfg(train_cfg)?;
        let (ptw, avg) =
            neural::conditional_mutual_information(ix, iy, iz, &d, dt.as_ref(), &fc, &tc);
        if !out_avg.is_null() {
            unsafe { *out_avg = avg };
        }
        if !out_local.is_null() {
            unsafe { copy_to_out(out_local, ptw.as_slice().unwrap(), "out_local")? };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_neural_kl_divergence(
    flow_posterior: *const nthwise_flow_t,
    flow_prior: *const nthwise_flow_t,
    n_samples: usize,
    seed: u64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if flow_posterior.is_null() {
            return Err(err_null("flow_posterior"));
        }
        if flow_prior.is_null() {
            return Err(err_null("flow_prior"));
        }
        let fp = unsafe { &(*flow_posterior).inner };
        let fq = unsafe { &(*flow_prior).inner };
        let (ptw, avg) =
            neural::kullback_leibler_divergence(fp, fq, n_samples, seed).map_err(err_comp)?;
        if !out_avg.is_null() {
            unsafe { *out_avg = avg };
        }
        if !out_local.is_null() {
            unsafe { copy_to_out(out_local, ptw.as_slice().unwrap(), "out_local")? };
        }
        Ok(())
    })
}

macro_rules! neural_multi_fn {
    ($fn_name:ident, $rust_fn:path) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $fn_name(
            idxs: *const usize,
            n_idxs: usize,
            data: *const f64,
            n_samples: usize,
            n_vars: usize,
            data_test: *const f64,
            n_test: usize,
            flow_cfg: *const nthwise_flow_config_t,
            train_cfg: *const nthwise_train_config_t,
            out_avg: *mut f64,
            out_local: *mut f64,
        ) -> nthwise_status_t {
            ffi_try(|| {
                let id = unsafe { slice_from_ptr(idxs, n_idxs, "idxs")? };
                let d = unsafe { array2_from_ptr(data, n_samples, n_vars, "data")? };
                let dt = unsafe { opt_test_data(data_test, n_test, n_vars)? };
                check_columns_opt(&d, dt.as_ref(), &[id], true)?;
                let fc = resolve_flow_cfg(flow_cfg)?;
                let tc = resolve_train_cfg(train_cfg)?;
                let (ptw, avg) = $rust_fn(id, &d, dt.as_ref(), &fc, &tc);
                if !out_avg.is_null() {
                    unsafe { *out_avg = avg };
                }
                if !out_local.is_null() {
                    unsafe { copy_to_out(out_local, ptw.as_slice().unwrap(), "out_local")? };
                }
                Ok(())
            })
        }
    };
}

neural_multi_fn!(nthwise_neural_total_correlation, neural::total_correlation);
neural_multi_fn!(nthwise_neural_dual_total_correlation, neural::dual_total_correlation);
neural_multi_fn!(nthwise_neural_s_information, neural::s_information);
neural_multi_fn!(nthwise_neural_o_information, neural::o_information);
neural_multi_fn!(nthwise_neural_description_complexity, neural::description_complexity);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_neural_co_information(
    idxs: *const usize,
    n_idxs: usize,
    data: *const f64,
    n_samples: usize,
    n_vars: usize,
    data_test: *const f64,
    n_test: usize,
    flow_cfg: *const nthwise_flow_config_t,
    train_cfg: *const nthwise_train_config_t,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let id = unsafe { slice_from_ptr(idxs, n_idxs, "idxs")? };
        check_subset_size(id.len()).map_err(err_arg)?;
        let d = unsafe { array2_from_ptr(data, n_samples, n_vars, "data")? };
        let dt = unsafe { opt_test_data(data_test, n_test, n_vars)? };
        check_columns_opt(&d, dt.as_ref(), &[id], true)?;
        let fc = resolve_flow_cfg(flow_cfg)?;
        let tc = resolve_train_cfg(train_cfg)?;
        let (ptw, avg) = neural::co_information(id, &d, dt.as_ref(), &fc, &tc);
        if !out_avg.is_null() {
            unsafe { *out_avg = avg };
        }
        if !out_local.is_null() {
            unsafe { copy_to_out(out_local, ptw.as_slice().unwrap(), "out_local")? };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_neural_higher_order_information(
    idxs: *const usize,
    n_idxs: usize,
    data: *const f64,
    n_samples: usize,
    n_vars: usize,
    data_test: *const f64,
    n_test: usize,
    flow_cfg: *const nthwise_flow_config_t,
    train_cfg: *const nthwise_train_config_t,
    out_res: *mut *mut nthwise_higher_order_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let id = unsafe { slice_from_ptr(idxs, n_idxs, "idxs")? };
        let d = unsafe { array2_from_ptr(data, n_samples, n_vars, "data")? };
        let dt = unsafe { opt_test_data(data_test, n_test, n_vars)? };
        check_columns_opt(&d, dt.as_ref(), &[id], true)?;
        let fc = resolve_flow_cfg(flow_cfg)?;
        let tc = resolve_train_cfg(train_cfg)?;
        let r = neural::higher_order_information(id, &d, dt.as_ref(), &fc, &tc);
        unsafe { *out_res = Box::into_raw(Box::new(nthwise_higher_order_result_t { inner: r })) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_neural_tse_complexity(
    idxs: *const usize,
    n_idxs: usize,
    num_samples: usize,
    data: *const f64,
    n_samples: usize,
    n_vars: usize,
    data_test: *const f64,
    n_test: usize,
    flow_cfg: *const nthwise_flow_config_t,
    train_cfg: *const nthwise_train_config_t,
    seed: u64,
    out_val: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_val.is_null() {
            return Err(err_null("out_val"));
        }
        if num_samples == 0 {
            return Err(err_arg("num_samples must be positive"));
        }
        let id = unsafe { slice_from_ptr(idxs, n_idxs, "idxs")? };
        let d = unsafe { array2_from_ptr(data, n_samples, n_vars, "data")? };
        let dt = unsafe { opt_test_data(data_test, n_test, n_vars)? };
        check_columns_opt(&d, dt.as_ref(), &[id], true)?;
        let fc = resolve_flow_cfg(flow_cfg)?;
        let tc = resolve_train_cfg(train_cfg)?;
        unsafe {
            *out_val = neural::tse_complexity(id, num_samples, &d, dt.as_ref(), &fc, &tc, seed);
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_neural_connected_information(
    idxs: *const usize,
    n_idxs: usize,
    data: *const f64,
    n_samples: usize,
    n_vars: usize,
    data_test: *const f64,
    n_test: usize,
    has_max_order: bool,
    maximum_order: usize,
    flow_cfg: *const nthwise_flow_config_t,
    train_cfg: *const nthwise_train_config_t,
    n_flow_samples: usize,
    has_n_bins: bool,
    n_bins: usize,
    seed: u64,
    out_vals: *mut f64,
    out_len: *mut usize,
) -> nthwise_status_t {
    ffi_try(|| {
        let id = unsafe { slice_from_ptr(idxs, n_idxs, "idxs")? };
        let d = unsafe { array2_from_ptr(data, n_samples, n_vars, "data")? };
        let dt = unsafe { opt_test_data(data_test, n_test, n_vars)? };
        check_columns_opt(&d, dt.as_ref(), &[id], true)?;
        let fc = resolve_flow_cfg(flow_cfg)?;
        let tc = resolve_train_cfg(train_cfg)?;
        let mo = if has_max_order { Some(maximum_order) } else { None };
        let nb = if has_n_bins { Some(n_bins) } else { None };
        let res = neural::connected_information(
            id,
            &d,
            dt.as_ref(),
            mo,
            &fc,
            &tc,
            n_flow_samples,
            nb,
            seed,
        )
        .map_err(err_comp)?;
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
pub unsafe extern "C" fn nthwise_neural_ped(
    data: *const f64,
    n_samples: usize,
    n_vars: usize,
    inputs: *const usize,
    n_inputs: usize,
    data_test: *const f64,
    n_test: usize,
    flow_cfg: *const nthwise_flow_config_t,
    train_cfg: *const nthwise_train_config_t,
    out_res: *mut *mut nthwise_decomp_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let d = unsafe { array2_from_ptr(data, n_samples, n_vars, "data")? };
        let dt = unsafe { opt_test_data(data_test, n_test, n_vars)? };
        let inp = unsafe { opt_slice_from_ptr(inputs, n_inputs) };
        check_columns_opt(&d, dt.as_ref(), &[], true)?;
        if let Some(cols) = inp {
            check_columns_opt(&d, None, &[cols], true)?;
        }
        let fc = resolve_flow_cfg(flow_cfg)?;
        let tc = resolve_train_cfg(train_cfg)?;
        let (ptw, avg) =
            neural::partial_entropy_decomposition(&d, inp, dt.as_ref(), &fc, &tc)
                .map_err(err_comp)?;
        let ptw2 = ptw
            .into_iter()
            .map(|(a, arr)| (a, arr.insert_axis(ndarray::Axis(0))))
            .collect();
        let res = nthwise_decomp_result_t::from_single_continuous(ptw2, avg);
        unsafe { *out_res = Box::into_raw(Box::new(res)) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_neural_pid(
    inputs: *const usize,
    n_inputs: usize,
    target: *const usize,
    n_target: usize,
    data: *const f64,
    n_samples: usize,
    n_vars: usize,
    data_test: *const f64,
    n_test: usize,
    redundancy_function: *const c_char,
    flow_cfg: *const nthwise_flow_config_t,
    train_cfg: *const nthwise_train_config_t,
    out_res: *mut *mut nthwise_decomp_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let inp = unsafe { slice_from_ptr(inputs, n_inputs, "inputs")? };
        let tgt = unsafe { slice_from_ptr(target, n_target, "target")? };
        let d = unsafe { array2_from_ptr(data, n_samples, n_vars, "data")? };
        let dt = unsafe { opt_test_data(data_test, n_test, n_vars)? };
        check_columns_opt(&d, dt.as_ref(), &[inp, tgt], true)?;
        let rf = unsafe { cstr_to_str(redundancy_function, "redundancy_function")? };
        let fc = resolve_flow_cfg(flow_cfg)?;
        let tc = resolve_train_cfg(train_cfg)?;
        let out = neural::partial_information_decomposition(
            inp,
            tgt,
            &d,
            dt.as_ref(),
            rf,
            &fc,
            &tc,
        )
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
pub unsafe extern "C" fn nthwise_neural_phiid(
    inputs: *const usize,
    n_inputs: usize,
    target: *const usize,
    n_target: usize,
    data: *const f64,
    n_samples: usize,
    n_vars: usize,
    data_test: *const f64,
    n_test: usize,
    redundancy_function: *const c_char,
    flow_cfg: *const nthwise_flow_config_t,
    train_cfg: *const nthwise_train_config_t,
    out_res: *mut *mut nthwise_decomp_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let inp = unsafe { slice_from_ptr(inputs, n_inputs, "inputs")? };
        let tgt = unsafe { slice_from_ptr(target, n_target, "target")? };
        let d = unsafe { array2_from_ptr(data, n_samples, n_vars, "data")? };
        let dt = unsafe { opt_test_data(data_test, n_test, n_vars)? };
        check_columns_opt(&d, dt.as_ref(), &[inp, tgt], true)?;
        let rf = unsafe { cstr_to_str(redundancy_function, "redundancy_function")? };
        let fc = resolve_flow_cfg(flow_cfg)?;
        let tc = resolve_train_cfg(train_cfg)?;
        let out = neural::integrated_information_decomposition(
            inp,
            tgt,
            &d,
            dt.as_ref(),
            rf,
            &fc,
            &tc,
        )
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
pub unsafe extern "C" fn nthwise_neural_gid(
    inputs: *const usize,
    n_inputs: usize,
    data_posterior: *const f64,
    n_post: usize,
    n_vars: usize,
    data_prior: *const f64,
    n_prior: usize,
    data_eval: *const f64,
    n_eval: usize,
    flow_cfg: *const nthwise_flow_config_t,
    train_cfg: *const nthwise_train_config_t,
    out_res: *mut *mut nthwise_decomp_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let inp = unsafe { slice_from_ptr(inputs, n_inputs, "inputs")? };
        let post = unsafe { array2_from_ptr(data_posterior, n_post, n_vars, "data_posterior")? };
        let prior = unsafe { array2_from_ptr(data_prior, n_prior, n_vars, "data_prior")? };
        let eval = unsafe { opt_test_data(data_eval, n_eval, n_vars)? };
        check_columns_opt(&post, eval.as_ref(), &[inp], true)?;
        check_columns_opt(&prior, Some(&post), &[inp], true)?;
        let fc = resolve_flow_cfg(flow_cfg)?;
        let tc = resolve_train_cfg(train_cfg)?;
        let (ptw, avg) = neural::generalized_information_decomposition(
            inp,
            &post,
            &prior,
            eval.as_ref(),
            &fc,
            &tc,
        )
        .map_err(err_comp)?;
        let ptw2 = ptw
            .into_iter()
            .map(|(a, arr)| (a, arr.insert_axis(ndarray::Axis(0))))
            .collect();
        let res = nthwise_decomp_result_t::from_single_continuous(ptw2, avg);
        unsafe { *out_res = Box::into_raw(Box::new(res)) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_neural_idep_pid(
    input_0: *const usize,
    n_input_0: usize,
    input_1: *const usize,
    n_input_1: usize,
    target: *const usize,
    n_target: usize,
    data: *const f64,
    n_samples: usize,
    n_vars: usize,
    data_test: *const f64,
    n_test: usize,
    flow_cfg: *const nthwise_flow_config_t,
    train_cfg: *const nthwise_train_config_t,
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
        let d = unsafe { array2_from_ptr(data, n_samples, n_vars, "data")? };
        let dt = unsafe { opt_test_data(data_test, n_test, n_vars)? };
        check_columns_opt(&d, dt.as_ref(), &[i0, i1, tgt], true)?;
        let fc = resolve_flow_cfg(flow_cfg)?;
        let tc = resolve_train_cfg(train_cfg)?;
        let nb = if has_n_bins { Some(n_bins) } else { None };
        let res = neural::idep_partial_information_decomposition(
            i0,
            i1,
            tgt,
            &d,
            dt.as_ref(),
            &fc,
            &tc,
            nb,
            seed,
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
pub unsafe extern "C" fn nthwise_neural_alpha_synergistic_entropy(
    idxs: *const usize,
    n_idxs: usize,
    data: *const f64,
    n_samples: usize,
    n_vars: usize,
    data_test: *const f64,
    n_test: usize,
    alpha: usize,
    has_num_samples: bool,
    num_samples: usize,
    definition: *const c_char,
    flow_cfg: *const nthwise_flow_config_t,
    train_cfg: *const nthwise_train_config_t,
    seed: u64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let id = unsafe { slice_from_ptr(idxs, n_idxs, "idxs")? };
        let d = unsafe { array2_from_ptr(data, n_samples, n_vars, "data")? };
        let dt = unsafe { opt_test_data(data_test, n_test, n_vars)? };
        check_columns_opt(&d, dt.as_ref(), &[id], true)?;
        let def = unsafe { cstr_to_str(definition, "definition")? };
        let fc = resolve_flow_cfg(flow_cfg)?;
        let tc = resolve_train_cfg(train_cfg)?;
        let ns = if has_num_samples { Some(num_samples) } else { None };
        let (ptw, avg) =
            neural::alpha_synergistic_entropy(id, &d, dt.as_ref(), alpha, ns, def, &fc, &tc, seed)
                .map_err(err_comp)?;
        if !out_avg.is_null() {
            unsafe { *out_avg = avg };
        }
        if !out_local.is_null() {
            unsafe { copy_to_out(out_local, ptw.as_slice().unwrap(), "out_local")? };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_neural_partial_entropy_spectra(
    idxs: *const usize,
    n_idxs: usize,
    data: *const f64,
    n_samples: usize,
    n_vars: usize,
    data_test: *const f64,
    n_test: usize,
    has_num_samples: bool,
    num_samples: usize,
    definition: *const c_char,
    flow_cfg: *const nthwise_flow_config_t,
    train_cfg: *const nthwise_train_config_t,
    seed: u64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let id = unsafe { slice_from_ptr(idxs, n_idxs, "idxs")? };
        let d = unsafe { array2_from_ptr(data, n_samples, n_vars, "data")? };
        let dt = unsafe { opt_test_data(data_test, n_test, n_vars)? };
        check_columns_opt(&d, dt.as_ref(), &[id], true)?;
        let def = unsafe { cstr_to_str(definition, "definition")? };
        let fc = resolve_flow_cfg(flow_cfg)?;
        let tc = resolve_train_cfg(train_cfg)?;
        let ns = if has_num_samples { Some(num_samples) } else { None };
        let (ptw, avg) =
            neural::partial_entropy_spectra(id, &d, dt.as_ref(), ns, def, &fc, &tc, seed)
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
pub unsafe extern "C" fn nthwise_neural_partial_kl_spectra(
    idxs: *const usize,
    n_idxs: usize,
    data_posterior: *const f64,
    n_post: usize,
    n_vars: usize,
    data_prior: *const f64,
    n_prior: usize,
    data_eval: *const f64,
    n_eval: usize,
    has_num_samples: bool,
    num_samples: usize,
    definition: *const c_char,
    flow_cfg: *const nthwise_flow_config_t,
    train_cfg: *const nthwise_train_config_t,
    seed: u64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let id = unsafe { slice_from_ptr(idxs, n_idxs, "idxs")? };
        let post = unsafe { array2_from_ptr(data_posterior, n_post, n_vars, "data_posterior")? };
        let prior = unsafe { array2_from_ptr(data_prior, n_prior, n_vars, "data_prior")? };
        let eval = unsafe { opt_test_data(data_eval, n_eval, n_vars)? };
        check_columns_opt(&post, eval.as_ref(), &[id], true)?;
        check_columns_opt(&prior, Some(&post), &[id], true)?;
        let def = unsafe { cstr_to_str(definition, "definition")? };
        let fc = resolve_flow_cfg(flow_cfg)?;
        let tc = resolve_train_cfg(train_cfg)?;
        let ns = if has_num_samples { Some(num_samples) } else { None };
        let (ptw, avg) = neural::partial_kullback_leibler_spectra(
            id,
            &post,
            &prior,
            eval.as_ref(),
            ns,
            def,
            &fc,
            &tc,
            seed,
        )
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
pub unsafe extern "C" fn nthwise_neural_partial_tc_spectra(
    idxs: *const usize,
    n_idxs: usize,
    data: *const f64,
    n_samples: usize,
    n_vars: usize,
    data_test: *const f64,
    n_test: usize,
    has_num_samples: bool,
    num_samples: usize,
    definition: *const c_char,
    flow_cfg: *const nthwise_flow_config_t,
    train_cfg: *const nthwise_train_config_t,
    seed: u64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let id = unsafe { slice_from_ptr(idxs, n_idxs, "idxs")? };
        let d = unsafe { array2_from_ptr(data, n_samples, n_vars, "data")? };
        let dt = unsafe { opt_test_data(data_test, n_test, n_vars)? };
        check_columns_opt(&d, dt.as_ref(), &[id], true)?;
        let def = unsafe { cstr_to_str(definition, "definition")? };
        let fc = resolve_flow_cfg(flow_cfg)?;
        let tc = resolve_train_cfg(train_cfg)?;
        let ns = if has_num_samples { Some(num_samples) } else { None };
        let (ptw, avg) =
            neural::partial_total_correlation_spectra(id, &d, dt.as_ref(), ns, def, &fc, &tc, seed)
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
pub unsafe extern "C" fn nthwise_neural_partial_info_spectra(
    inputs: *const usize,
    n_inputs: usize,
    target: *const usize,
    n_target: usize,
    data: *const f64,
    n_samples: usize,
    n_vars: usize,
    data_test: *const f64,
    n_test: usize,
    has_num_samples: bool,
    num_samples: usize,
    definition: *const c_char,
    flow_cfg: *const nthwise_flow_config_t,
    train_cfg: *const nthwise_train_config_t,
    seed: u64,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let inp = unsafe { slice_from_ptr(inputs, n_inputs, "inputs")? };
        let tgt = unsafe { slice_from_ptr(target, n_target, "target")? };
        let d = unsafe { array2_from_ptr(data, n_samples, n_vars, "data")? };
        let dt = unsafe { opt_test_data(data_test, n_test, n_vars)? };
        check_columns_opt(&d, dt.as_ref(), &[inp, tgt], true)?;
        let def = unsafe { cstr_to_str(definition, "definition")? };
        let fc = resolve_flow_cfg(flow_cfg)?;
        let tc = resolve_train_cfg(train_cfg)?;
        let ns = if has_num_samples { Some(num_samples) } else { None };
        let (ptw, avg) = neural::partial_information_spectra(
            inp,
            tgt,
            &d,
            dt.as_ref(),
            ns,
            def,
            &fc,
            &tc,
            seed,
        )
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
pub unsafe extern "C" fn nthwise_neural_differential_entropy_rate(
    idxs: *const usize,
    n_idxs: usize,
    data: *const f64,
    n_samples: usize,
    n_vars: usize,
    lag: usize,
    data_test: *const f64,
    n_test: usize,
    flow_cfg: *const nthwise_flow_config_t,
    train_cfg: *const nthwise_train_config_t,
    out_avg: *mut f64,
    out_local: *mut f64,
    out_flow: *mut *mut nthwise_flow_t,
) -> nthwise_status_t {
    ffi_try(|| {
        let id = unsafe { slice_from_ptr(idxs, n_idxs, "idxs")? };
        let d = unsafe { array2_from_ptr(data, n_samples, n_vars, "data")? };
        let dt = unsafe { opt_test_data(data_test, n_test, n_vars)? };
        check_columns_opt(&d, dt.as_ref(), &[id], true)?;
        let fc = resolve_flow_cfg(flow_cfg)?;
        let tc = resolve_train_cfg(train_cfg)?;
        let (ptw, avg, flow) =
            neural::differential_entropy_rate(id, &d, lag, dt.as_ref(), &fc, &tc)
                .map_err(err_comp)?;
        if !out_avg.is_null() {
            unsafe { *out_avg = avg };
        }
        if !out_local.is_null() {
            unsafe { copy_to_out(out_local, ptw.as_slice().unwrap(), "out_local")? };
        }
        if !out_flow.is_null() {
            unsafe { *out_flow = Box::into_raw(Box::new(nthwise_flow_t { inner: flow })) };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_neural_mutual_information_rate(
    idxs_x: *const usize,
    n_x: usize,
    idxs_y: *const usize,
    n_y: usize,
    data: *const f64,
    n_samples: usize,
    n_vars: usize,
    lag: usize,
    data_test: *const f64,
    n_test: usize,
    flow_cfg: *const nthwise_flow_config_t,
    train_cfg: *const nthwise_train_config_t,
    out_avg: *mut f64,
    out_local: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let ix = unsafe { slice_from_ptr(idxs_x, n_x, "idxs_x")? };
        let iy = unsafe { slice_from_ptr(idxs_y, n_y, "idxs_y")? };
        let d = unsafe { array2_from_ptr(data, n_samples, n_vars, "data")? };
        let dt = unsafe { opt_test_data(data_test, n_test, n_vars)? };
        check_columns_opt(&d, dt.as_ref(), &[ix, iy], false)?;
        let fc = resolve_flow_cfg(flow_cfg)?;
        let tc = resolve_train_cfg(train_cfg)?;
        let (ptw, avg) =
            neural::mutual_information_rate(ix, iy, &d, lag, dt.as_ref(), &fc, &tc)
                .map_err(err_comp)?;
        if !out_avg.is_null() {
            unsafe { *out_avg = avg };
        }
        if !out_local.is_null() {
            unsafe { copy_to_out(out_local, ptw.as_slice().unwrap(), "out_local")? };
        }
        Ok(())
    })
}

macro_rules! neural_rate_fn {
    ($fn_name:ident, $rust_fn:path) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $fn_name(
            idxs: *const usize,
            n_idxs: usize,
            data: *const f64,
            n_samples: usize,
            n_vars: usize,
            lag: usize,
            data_test: *const f64,
            n_test: usize,
            flow_cfg: *const nthwise_flow_config_t,
            train_cfg: *const nthwise_train_config_t,
            out_avg: *mut f64,
            out_local: *mut f64,
        ) -> nthwise_status_t {
            ffi_try(|| {
                let id = unsafe { slice_from_ptr(idxs, n_idxs, "idxs")? };
                let d = unsafe { array2_from_ptr(data, n_samples, n_vars, "data")? };
                let dt = unsafe { opt_test_data(data_test, n_test, n_vars)? };
                check_columns_opt(&d, dt.as_ref(), &[id], true)?;
                let fc = resolve_flow_cfg(flow_cfg)?;
                let tc = resolve_train_cfg(train_cfg)?;
                let (ptw, avg) = $rust_fn(id, &d, lag, dt.as_ref(), &fc, &tc).map_err(err_comp)?;
                if !out_avg.is_null() {
                    unsafe { *out_avg = avg };
                }
                if !out_local.is_null() {
                    unsafe { copy_to_out(out_local, ptw.as_slice().unwrap(), "out_local")? };
                }
                Ok(())
            })
        }
    };
}

neural_rate_fn!(nthwise_neural_total_correlation_rate, neural::total_correlation_rate);
neural_rate_fn!(
    nthwise_neural_dual_total_correlation_rate,
    neural::dual_total_correlation_rate
);
neural_rate_fn!(nthwise_neural_s_information_rate, neural::s_information_rate);
neural_rate_fn!(nthwise_neural_o_information_rate, neural::o_information_rate);
