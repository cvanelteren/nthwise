//! C99 FFI bindings for `nthwise::impact`.

use crate::types::{
    nthwise_causal_impact_result_t, nthwise_decay_fit_t, nthwise_flow_config_t,
    nthwise_impact_result_t, nthwise_partitioned_impact_result_t, nthwise_train_config_t,
};
use crate::{
    array2_from_ptr, array3_from_ptr, copy_array2_rowmajor, copy_array3_rowmajor, copy_to_out,
    cstr_to_str, err_arg, err_comp, err_null, ffi_try, nthwise_status_t, opt_slice_from_ptr,
    slice_from_ptr,
};
use ndarray::ArrayView3;
use nthwise::impact;
use nthwise::neural::{FlowConfig, TrainConfig};
use std::ffi::c_char;

fn resolve_flow_cfg(
    ptr: *const nthwise_flow_config_t,
) -> Result<FlowConfig, (nthwise_status_t, String)> {
    let cfg = if ptr.is_null() {
        FlowConfig::default()
    } else {
        unsafe { *ptr }.into()
    };
    if cfg.hidden_features == 0 || cfg.dropout_probability != 0.0 {
        return Err(err_arg(
            "Use positive hidden_features and dropout_probability=0",
        ));
    }
    Ok(cfg)
}

fn resolve_train_cfg(
    ptr: *const nthwise_train_config_t,
) -> Result<TrainConfig, (nthwise_status_t, String)> {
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

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_fit_decay_curve(
    lags: *const f64,
    values: *const f64,
    n_lags: usize,
    model: *const c_char,
    horizon: *const c_char,
    out_fit: *mut *mut nthwise_decay_fit_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_fit.is_null() {
            return Err(err_null("out_fit"));
        }
        let l = unsafe { slice_from_ptr(lags, n_lags, "lags")? };
        let v = unsafe { slice_from_ptr(values, n_lags, "values")? };
        let m = unsafe { cstr_to_str(model, "model")? };
        let h = unsafe { cstr_to_str(horizon, "horizon")? };
        let fit = impact::fit_decay_curve(l, v, m, h).map_err(err_comp)?;
        unsafe { *out_fit = Box::into_raw(Box::new(nthwise_decay_fit_t { inner: fit })) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_fit_decay_matrix(
    mi_curves: *const f64,
    n_nodes: usize,
    n_lags: usize,
    lags: *const f64,
    model: *const c_char,
    horizon: *const c_char,
    out_res: *mut *mut nthwise_impact_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let mc = unsafe { array2_from_ptr(mi_curves, n_nodes, n_lags, "mi_curves")? };
        let l = unsafe { slice_from_ptr(lags, n_lags, "lags")? };
        let m = unsafe { cstr_to_str(model, "model")? };
        let h = unsafe { cstr_to_str(horizon, "horizon")? };
        let res = impact::fit_information_decay_matrix(&mc, l, m, h).map_err(err_comp)?;
        unsafe { *out_res = Box::into_raw(Box::new(nthwise_impact_result_t { inner: res })) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_node_roles(
    imp: *const f64,
    asym: *const f64,
    n_nodes: usize,
    out_roles: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let iv = unsafe { slice_from_ptr(imp, n_nodes, "imp")? };
        let av = unsafe { slice_from_ptr(asym, n_nodes, "asym")? };
        let r = impact::node_roles(iv, av).map_err(err_comp)?;
        unsafe { copy_to_out(out_roles, &r, "out_roles") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_node_roles_partitioned(
    imp: *const f64,
    asym: *const f64,
    n_partitions: usize,
    n_nodes: usize,
    out_roles: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let im = unsafe { array2_from_ptr(imp, n_partitions, n_nodes, "imp")? };
        let am = unsafe { array2_from_ptr(asym, n_partitions, n_nodes, "asym")? };
        let r = impact::node_roles_partitioned(&im, &am).map_err(err_comp)?;
        unsafe { copy_to_out(out_roles, &r, "out_roles") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_exact_markov_decay(
    transition_matrix: *const f64,
    n_joint_states: usize,
    state_table: *const i64,
    n_nodes: usize,
    initial_dist: *const f64,
    lags: *const usize,
    n_lags: usize,
    mode: *const c_char,
    out_mi_curves: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let tm = unsafe {
            array2_from_ptr(transition_matrix, n_joint_states, n_joint_states, "transition_matrix")?
        };
        let st = unsafe { array2_from_ptr(state_table, n_joint_states, n_nodes, "state_table")? };
        let init = unsafe { opt_slice_from_ptr(initial_dist, n_joint_states) };
        let lg = unsafe { slice_from_ptr(lags, n_lags, "lags")? };
        let md = unsafe { cstr_to_str(mode, "mode")? };
        let out = impact::exact_markov_information_decay(&tm, &st, init, lg, md).map_err(err_comp)?;
        unsafe { copy_array2_rowmajor(out_mi_curves, &out, "out_mi_curves") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_exact_markov(
    transition_matrix: *const f64,
    n_joint_states: usize,
    state_table: *const i64,
    n_nodes: usize,
    initial_dist: *const f64,
    lags: *const usize,
    n_lags: usize,
    mode: *const c_char,
    model: *const c_char,
    horizon: *const c_char,
    out_res: *mut *mut nthwise_impact_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let tm = unsafe {
            array2_from_ptr(transition_matrix, n_joint_states, n_joint_states, "transition_matrix")?
        };
        let st = unsafe { array2_from_ptr(state_table, n_joint_states, n_nodes, "state_table")? };
        let init = unsafe { opt_slice_from_ptr(initial_dist, n_joint_states) };
        let lg = unsafe { slice_from_ptr(lags, n_lags, "lags")? };
        let md = unsafe { cstr_to_str(mode, "mode")? };
        let mdl = unsafe { cstr_to_str(model, "model")? };
        let hor = unsafe { cstr_to_str(horizon, "horizon")? };
        let res = impact::exact_markov_information_impact(&tm, &st, init, lg, md, mdl, hor)
            .map_err(err_comp)?;
        unsafe { *out_res = Box::into_raw(Box::new(nthwise_impact_result_t { inner: res })) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_exact_markov_partitioned(
    transition_matrix: *const f64,
    n_joint_states: usize,
    state_table: *const i64,
    n_nodes: usize,
    partition: *const i64,
    initial_dist: *const f64,
    lags: *const usize,
    n_lags: usize,
    mode: *const c_char,
    model: *const c_char,
    horizon: *const c_char,
    out_res: *mut *mut nthwise_partitioned_impact_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let tm = unsafe {
            array2_from_ptr(transition_matrix, n_joint_states, n_joint_states, "transition_matrix")?
        };
        let st = unsafe { array2_from_ptr(state_table, n_joint_states, n_nodes, "state_table")? };
        let part = unsafe { slice_from_ptr(partition, n_joint_states, "partition")? };
        let init = unsafe { opt_slice_from_ptr(initial_dist, n_joint_states) };
        let lg = unsafe { slice_from_ptr(lags, n_lags, "lags")? };
        let md = unsafe { cstr_to_str(mode, "mode")? };
        let mdl = unsafe { cstr_to_str(model, "model")? };
        let hor = unsafe { cstr_to_str(horizon, "horizon")? };
        let res = impact::exact_markov_partitioned_information_impact(
            &tm, &st, part, init, lg, md, mdl, hor,
        )
        .map_err(err_comp)?;
        unsafe {
            *out_res = Box::into_raw(Box::new(nthwise_partitioned_impact_result_t { inner: res }));
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_discrete_partitioned(
    data: *const i64,
    n_vars: usize,
    n_samples: usize,
    partition: *const i64,
    lags: *const usize,
    n_lags: usize,
    target_idxs: *const usize,
    n_targets: usize,
    source_idxs: *const usize,
    n_sources: usize,
    mode: *const c_char,
    model: *const c_char,
    horizon: *const c_char,
    bias_correction: bool,
    min_samples: usize,
    out_res: *mut *mut nthwise_partitioned_impact_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let part = unsafe { slice_from_ptr(partition, n_samples, "partition")? };
        let lg = unsafe { slice_from_ptr(lags, n_lags, "lags")? };
        let tgts = unsafe { opt_slice_from_ptr(target_idxs, n_targets) };
        let srcs = unsafe { opt_slice_from_ptr(source_idxs, n_sources) };
        let md = unsafe { cstr_to_str(mode, "mode")? };
        let mdl = unsafe { cstr_to_str(model, "model")? };
        let hor = unsafe { cstr_to_str(horizon, "horizon")? };
        let res = impact::discrete_partitioned_information_impact(
            &d,
            part,
            lg,
            tgts,
            srcs,
            md,
            mdl,
            hor,
            bias_correction,
            min_samples,
        )
        .map_err(err_comp)?;
        unsafe {
            *out_res = Box::into_raw(Box::new(nthwise_partitioned_impact_result_t { inner: res }));
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_mi_decay_from_conditional(
    conditionals_4d: *const f64,
    n_snapshots: usize,
    n_lags: usize,
    n_nodes: usize,
    n_states: usize,
    snapshot_probs: *const f64,
    out_px: *mut f64,
    out_mi: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let block = n_lags
            .checked_mul(n_nodes)
            .and_then(|v| v.checked_mul(n_states))
            .ok_or_else(|| err_arg("Shape overflow for conditionals"))?;
        let total = n_snapshots
            .checked_mul(block)
            .ok_or_else(|| err_arg("Shape overflow for conditionals"))?;
        let flat = unsafe { slice_from_ptr(conditionals_4d, total, "conditionals_4d")? };
        let probs = unsafe { slice_from_ptr(snapshot_probs, n_snapshots, "snapshot_probs")? };
        let mut views: Vec<ArrayView3<f64>> = Vec::with_capacity(n_snapshots);
        for s in 0..n_snapshots {
            let v = ArrayView3::from_shape(
                (n_lags, n_nodes, n_states),
                &flat[s * block..(s + 1) * block],
            )
            .map_err(|e| err_arg(format!("Invalid conditional shape: {e}")))?;
            views.push(v);
        }
        let (px, mi) =
            impact::mutual_information_decay_from_conditional(&views, probs).map_err(err_comp)?;
        if !out_px.is_null() {
            unsafe { copy_array3_rowmajor(out_px, &px, "out_px")? };
        }
        if !out_mi.is_null() {
            unsafe { copy_array2_rowmajor(out_mi, &mi, "out_mi")? };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_pt_bayescount(
    probs: *const f64,
    len: usize,
    nt: usize,
    out_val: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_val.is_null() {
            return Err(err_null("out_val"));
        }
        let p = unsafe { slice_from_ptr(probs, len, "probs")? };
        let count = impact::pt_bayescount(p, nt);
        if !count.is_finite() {
            return Err(err_comp(
                "Expected probabilities summing to one and a positive trial count",
            ));
        }
        unsafe { *out_val = count };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_panzeri_treves_decay_bias(
    px: *const f64,
    conditionals_4d: *const f64,
    n_snapshots: usize,
    n_lags: usize,
    n_nodes: usize,
    n_states: usize,
    repeats: usize,
    out_bias: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let px_v = unsafe { array3_from_ptr(px, n_lags, n_nodes, n_states, "px")? };
        let block = n_lags
            .checked_mul(n_nodes)
            .and_then(|v| v.checked_mul(n_states))
            .ok_or_else(|| err_arg("Shape overflow for conditionals"))?;
        let total = n_snapshots
            .checked_mul(block)
            .ok_or_else(|| err_arg("Shape overflow for conditionals"))?;
        let flat = unsafe { slice_from_ptr(conditionals_4d, total, "conditionals_4d")? };
        let mut views: Vec<ArrayView3<f64>> = Vec::with_capacity(n_snapshots);
        for s in 0..n_snapshots {
            let v = ArrayView3::from_shape(
                (n_lags, n_nodes, n_states),
                &flat[s * block..(s + 1) * block],
            )
            .map_err(|e| err_arg(format!("Invalid conditional shape: {e}")))?;
            views.push(v);
        }
        let bias =
            impact::panzeri_treves_decay_bias(&px_v, &views, repeats).map_err(err_comp)?;
        unsafe { copy_array2_rowmajor(out_bias, &bias, "out_bias") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_hellinger_distance_curve(
    p1: *const f64,
    p2: *const f64,
    n_lags: usize,
    n_nodes: usize,
    n_states: usize,
    out_dist: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let a = unsafe { array3_from_ptr(p1, n_lags, n_nodes, n_states, "p1")? };
        let b = unsafe { array3_from_ptr(p2, n_lags, n_nodes, n_states, "p2")? };
        let h = impact::hellinger_distance_curve(&a, &b).map_err(err_comp)?;
        unsafe { copy_array2_rowmajor(out_dist, &h, "out_dist") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_causal_impact(
    p_nudge: *const f64,
    p_ctrl: *const f64,
    n_lags: usize,
    n_nodes: usize,
    n_states: usize,
    lags: *const f64,
    model: *const c_char,
    horizon: *const c_char,
    bits: bool,
    out_res: *mut *mut nthwise_causal_impact_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let pn = unsafe { array3_from_ptr(p_nudge, n_lags, n_nodes, n_states, "p_nudge")? };
        let pc = unsafe { array3_from_ptr(p_ctrl, n_lags, n_nodes, n_states, "p_ctrl")? };
        let lg = unsafe { opt_slice_from_ptr(lags, n_lags) };
        let mdl = unsafe { cstr_to_str(model, "model")? };
        let hor = unsafe { cstr_to_str(horizon, "horizon")? };
        let (fit, kl_per_node, kl_total) =
            impact::causal_impact(&pn, &pc, lg, mdl, hor, bits).map_err(err_comp)?;
        unsafe {
            *out_res = Box::into_raw(Box::new(nthwise_causal_impact_result_t {
                fit,
                kl_per_node,
                kl_total,
            }));
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_discrete_decay(
    data: *const i64,
    n_vars: usize,
    n_samples: usize,
    lags: *const usize,
    n_lags: usize,
    target_idxs: *const usize,
    n_targets: usize,
    source_idxs: *const usize,
    n_sources: usize,
    mode: *const c_char,
    bias_correction: bool,
    out_mi_curves: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let lg = unsafe { slice_from_ptr(lags, n_lags, "lags")? };
        let tgts = unsafe { opt_slice_from_ptr(target_idxs, n_targets) };
        let srcs = unsafe { opt_slice_from_ptr(source_idxs, n_sources) };
        let md = unsafe { cstr_to_str(mode, "mode")? };
        let out = impact::discrete_information_decay(&d, lg, tgts, srcs, md, bias_correction)
            .map_err(err_comp)?;
        unsafe { copy_array2_rowmajor(out_mi_curves, &out, "out_mi_curves") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_discrete(
    data: *const i64,
    n_vars: usize,
    n_samples: usize,
    lags: *const usize,
    n_lags: usize,
    target_idxs: *const usize,
    n_targets: usize,
    source_idxs: *const usize,
    n_sources: usize,
    mode: *const c_char,
    model: *const c_char,
    horizon: *const c_char,
    bias_correction: bool,
    out_res: *mut *mut nthwise_impact_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let lg = unsafe { slice_from_ptr(lags, n_lags, "lags")? };
        let tgts = unsafe { opt_slice_from_ptr(target_idxs, n_targets) };
        let srcs = unsafe { opt_slice_from_ptr(source_idxs, n_sources) };
        let md = unsafe { cstr_to_str(mode, "mode")? };
        let mdl = unsafe { cstr_to_str(model, "model")? };
        let hor = unsafe { cstr_to_str(horizon, "horizon")? };
        let res = impact::discrete_information_impact(
            &d,
            lg,
            tgts,
            srcs,
            md,
            mdl,
            hor,
            bias_correction,
        )
        .map_err(err_comp)?;
        unsafe { *out_res = Box::into_raw(Box::new(nthwise_impact_result_t { inner: res })) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_gaussian_decay(
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    lags: *const usize,
    n_lags: usize,
    target_idxs: *const usize,
    n_targets: usize,
    source_idxs: *const usize,
    n_sources: usize,
    mode: *const c_char,
    out_mi_curves: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let lg = unsafe { slice_from_ptr(lags, n_lags, "lags")? };
        let tgts = unsafe { opt_slice_from_ptr(target_idxs, n_targets) };
        let srcs = unsafe { opt_slice_from_ptr(source_idxs, n_sources) };
        let md = unsafe { cstr_to_str(mode, "mode")? };
        let out = impact::gaussian_information_decay(&d, lg, tgts, srcs, md).map_err(err_comp)?;
        unsafe { copy_array2_rowmajor(out_mi_curves, &out, "out_mi_curves") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_gaussian(
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    lags: *const usize,
    n_lags: usize,
    target_idxs: *const usize,
    n_targets: usize,
    source_idxs: *const usize,
    n_sources: usize,
    mode: *const c_char,
    model: *const c_char,
    horizon: *const c_char,
    out_res: *mut *mut nthwise_impact_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let lg = unsafe { slice_from_ptr(lags, n_lags, "lags")? };
        let tgts = unsafe { opt_slice_from_ptr(target_idxs, n_targets) };
        let srcs = unsafe { opt_slice_from_ptr(source_idxs, n_sources) };
        let md = unsafe { cstr_to_str(mode, "mode")? };
        let mdl = unsafe { cstr_to_str(model, "model")? };
        let hor = unsafe { cstr_to_str(horizon, "horizon")? };
        let res = impact::gaussian_information_impact(&d, lg, tgts, srcs, md, mdl, hor)
            .map_err(err_comp)?;
        unsafe { *out_res = Box::into_raw(Box::new(nthwise_impact_result_t { inner: res })) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_knn_decay(
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    lags: *const usize,
    n_lags: usize,
    k: usize,
    target_idxs: *const usize,
    n_targets: usize,
    source_idxs: *const usize,
    n_sources: usize,
    mode: *const c_char,
    algorithm: usize,
    p: f64,
    out_mi_curves: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let lg = unsafe { slice_from_ptr(lags, n_lags, "lags")? };
        let tgts = unsafe { opt_slice_from_ptr(target_idxs, n_targets) };
        let srcs = unsafe { opt_slice_from_ptr(source_idxs, n_sources) };
        let md = unsafe { cstr_to_str(mode, "mode")? };
        let out = impact::knn_information_decay(&d, lg, k, tgts, srcs, md, algorithm, p)
            .map_err(err_comp)?;
        unsafe { copy_array2_rowmajor(out_mi_curves, &out, "out_mi_curves") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_knn(
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    lags: *const usize,
    n_lags: usize,
    k: usize,
    target_idxs: *const usize,
    n_targets: usize,
    source_idxs: *const usize,
    n_sources: usize,
    mode: *const c_char,
    model: *const c_char,
    horizon: *const c_char,
    algorithm: usize,
    p: f64,
    out_res: *mut *mut nthwise_impact_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let lg = unsafe { slice_from_ptr(lags, n_lags, "lags")? };
        let tgts = unsafe { opt_slice_from_ptr(target_idxs, n_targets) };
        let srcs = unsafe { opt_slice_from_ptr(source_idxs, n_sources) };
        let md = unsafe { cstr_to_str(mode, "mode")? };
        let mdl = unsafe { cstr_to_str(model, "model")? };
        let hor = unsafe { cstr_to_str(horizon, "horizon")? };
        let res =
            impact::knn_information_impact(&d, lg, k, tgts, srcs, md, mdl, hor, algorithm, p)
                .map_err(err_comp)?;
        unsafe { *out_res = Box::into_raw(Box::new(nthwise_impact_result_t { inner: res })) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_neural_decay(
    data: *const f64,
    n_samples: usize,
    n_vars: usize,
    lags: *const usize,
    n_lags: usize,
    target_idxs: *const usize,
    n_targets: usize,
    source_idxs: *const usize,
    n_sources: usize,
    mode: *const c_char,
    flow_cfg: *const nthwise_flow_config_t,
    train_cfg: *const nthwise_train_config_t,
    out_mi_curves: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let d = unsafe { array2_from_ptr(data, n_samples, n_vars, "data")? };
        let lg = unsafe { slice_from_ptr(lags, n_lags, "lags")? };
        let tgts = unsafe { opt_slice_from_ptr(target_idxs, n_targets) };
        let srcs = unsafe { opt_slice_from_ptr(source_idxs, n_sources) };
        let md = unsafe { cstr_to_str(mode, "mode")? };
        let fc = resolve_flow_cfg(flow_cfg)?;
        let tc = resolve_train_cfg(train_cfg)?;
        let out = impact::neural_information_decay(&d, lg, tgts, srcs, md, &fc, &tc)
            .map_err(err_comp)?;
        unsafe { copy_array2_rowmajor(out_mi_curves, &out, "out_mi_curves") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_neural(
    data: *const f64,
    n_samples: usize,
    n_vars: usize,
    lags: *const usize,
    n_lags: usize,
    target_idxs: *const usize,
    n_targets: usize,
    source_idxs: *const usize,
    n_sources: usize,
    mode: *const c_char,
    model: *const c_char,
    horizon: *const c_char,
    flow_cfg: *const nthwise_flow_config_t,
    train_cfg: *const nthwise_train_config_t,
    out_res: *mut *mut nthwise_impact_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let d = unsafe { array2_from_ptr(data, n_samples, n_vars, "data")? };
        let lg = unsafe { slice_from_ptr(lags, n_lags, "lags")? };
        let tgts = unsafe { opt_slice_from_ptr(target_idxs, n_targets) };
        let srcs = unsafe { opt_slice_from_ptr(source_idxs, n_sources) };
        let md = unsafe { cstr_to_str(mode, "mode")? };
        let mdl = unsafe { cstr_to_str(model, "model")? };
        let hor = unsafe { cstr_to_str(horizon, "horizon")? };
        let fc = resolve_flow_cfg(flow_cfg)?;
        let tc = resolve_train_cfg(train_cfg)?;
        let res = impact::neural_information_impact(&d, lg, tgts, srcs, md, mdl, hor, &fc, &tc)
            .map_err(err_comp)?;
        unsafe { *out_res = Box::into_raw(Box::new(nthwise_impact_result_t { inner: res })) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_mixed_decay(
    discrete_vars: *const i64,
    n_disc: usize,
    continuous_vars: *const f64,
    n_cont: usize,
    n_samples: usize,
    lags: *const usize,
    n_lags: usize,
    target_idxs: *const usize,
    n_targets: usize,
    source_idxs: *const usize,
    n_sources: usize,
    mode: *const c_char,
    continuous_estimator: *const c_char,
    k: usize,
    out_mi_curves: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let dv = unsafe { array2_from_ptr(discrete_vars, n_disc, n_samples, "discrete_vars")? };
        let cv = unsafe { array2_from_ptr(continuous_vars, n_cont, n_samples, "continuous_vars")? };
        let lg = unsafe { slice_from_ptr(lags, n_lags, "lags")? };
        let tgts = unsafe { opt_slice_from_ptr(target_idxs, n_targets) };
        let srcs = unsafe { opt_slice_from_ptr(source_idxs, n_sources) };
        let md = unsafe { cstr_to_str(mode, "mode")? };
        let est = unsafe { cstr_to_str(continuous_estimator, "continuous_estimator")? };
        let out = impact::mixed_information_decay(&dv, &cv, lg, tgts, srcs, md, est, k)
            .map_err(err_comp)?;
        unsafe { copy_array2_rowmajor(out_mi_curves, &out, "out_mi_curves") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_mixed(
    discrete_vars: *const i64,
    n_disc: usize,
    continuous_vars: *const f64,
    n_cont: usize,
    n_samples: usize,
    lags: *const usize,
    n_lags: usize,
    target_idxs: *const usize,
    n_targets: usize,
    source_idxs: *const usize,
    n_sources: usize,
    mode: *const c_char,
    model: *const c_char,
    horizon: *const c_char,
    continuous_estimator: *const c_char,
    k: usize,
    out_res: *mut *mut nthwise_impact_result_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let dv = unsafe { array2_from_ptr(discrete_vars, n_disc, n_samples, "discrete_vars")? };
        let cv = unsafe { array2_from_ptr(continuous_vars, n_cont, n_samples, "continuous_vars")? };
        let lg = unsafe { slice_from_ptr(lags, n_lags, "lags")? };
        let tgts = unsafe { opt_slice_from_ptr(target_idxs, n_targets) };
        let srcs = unsafe { opt_slice_from_ptr(source_idxs, n_sources) };
        let md = unsafe { cstr_to_str(mode, "mode")? };
        let mdl = unsafe { cstr_to_str(model, "model")? };
        let hor = unsafe { cstr_to_str(horizon, "horizon")? };
        let est = unsafe { cstr_to_str(continuous_estimator, "continuous_estimator")? };
        let res = impact::mixed_information_impact(&dv, &cv, lg, tgts, srcs, md, mdl, hor, est, k)
            .map_err(err_comp)?;
        unsafe { *out_res = Box::into_raw(Box::new(nthwise_impact_result_t { inner: res })) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_from_conditional(
    conditionals_4d: *const f64,
    snapshot_probs: *const f64,
    n_snapshots: usize,
    n_lags: usize,
    n_nodes: usize,
    n_states: usize,
    has_repeats: bool,
    repeats: usize,
    lags: *const f64,
    model: *const c_char,
    horizon: *const c_char,
    out_res: *mut *mut nthwise_impact_result_t,
    out_px: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_res.is_null() {
            return Err(err_null("out_res"));
        }
        let block = n_lags
            .checked_mul(n_nodes)
            .and_then(|v| v.checked_mul(n_states))
            .ok_or_else(|| err_arg("Shape overflow for conditionals"))?;
        let total = n_snapshots
            .checked_mul(block)
            .ok_or_else(|| err_arg("Shape overflow for conditionals"))?;
        let flat = unsafe { slice_from_ptr(conditionals_4d, total, "conditionals_4d")? };
        let probs = unsafe { slice_from_ptr(snapshot_probs, n_snapshots, "snapshot_probs")? };
        let mdl = unsafe { cstr_to_str(model, "model")? };
        let hor = unsafe { cstr_to_str(horizon, "horizon")? };

        let mut views: Vec<ArrayView3<f64>> = Vec::with_capacity(n_snapshots);
        for s in 0..n_snapshots {
            let v = ArrayView3::from_shape(
                (n_lags, n_nodes, n_states),
                &flat[s * block..(s + 1) * block],
            )
            .map_err(|e| err_arg(format!("Invalid conditional shape: {e}")))?;
            views.push(v);
        }

        let (px, mut mi) =
            impact::mutual_information_decay_from_conditional(&views, probs).map_err(err_comp)?;
        if has_repeats {
            let observed: Vec<ArrayView3<f64>> = views
                .iter()
                .zip(probs.iter())
                .filter(|(_, p)| **p > 0.0)
                .map(|(v, _)| *v)
                .collect();
            let bias =
                impact::panzeri_treves_decay_bias(&px.view(), &observed, repeats).map_err(err_comp)?;
            for (m, &b) in mi.iter_mut().zip(bias.iter()) {
                *m = (*m - b).max(0.0);
            }
        }
        let mi_t = mi.t().to_owned();
        let default_lags: Vec<f64> = (0..n_lags).map(|i| i as f64).collect();
        let lag_slice = if lags.is_null() {
            &default_lags[..]
        } else {
            unsafe { slice_from_ptr(lags, n_lags, "lags")? }
        };
        let res = impact::fit_information_decay_matrix(&mi_t.view(), lag_slice, mdl, hor)
            .map_err(err_comp)?;
        if !out_px.is_null() {
            unsafe { copy_array3_rowmajor(out_px, &px, "out_px")? };
        }
        unsafe { *out_res = Box::into_raw(Box::new(nthwise_impact_result_t { inner: res })) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_discrete_asymptotic(
    data: *const i64,
    n_vars: usize,
    n_samples: usize,
    lags: *const usize,
    n_lags: usize,
    target_idxs: *const usize,
    n_targets: usize,
    source_idxs: *const usize,
    n_sources: usize,
    mode: *const c_char,
    model: *const c_char,
    bias_correction: bool,
    out_asymptotic: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let lg = unsafe { slice_from_ptr(lags, n_lags, "lags")? };
        let tgts = unsafe { opt_slice_from_ptr(target_idxs, n_targets) };
        let srcs = unsafe { opt_slice_from_ptr(source_idxs, n_sources) };
        let md = unsafe { cstr_to_str(mode, "mode")? };
        let mdl = unsafe { cstr_to_str(model, "model")? };
        let res = impact::discrete_information_impact(
            &d,
            lg,
            tgts,
            srcs,
            md,
            mdl,
            "infinite",
            bias_correction,
        )
        .map_err(err_comp)?;
        unsafe { copy_to_out(out_asymptotic, &res.asymptotic, "out_asymptotic") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_gaussian_asymptotic(
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    lags: *const usize,
    n_lags: usize,
    target_idxs: *const usize,
    n_targets: usize,
    source_idxs: *const usize,
    n_sources: usize,
    mode: *const c_char,
    model: *const c_char,
    out_asymptotic: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let lg = unsafe { slice_from_ptr(lags, n_lags, "lags")? };
        let tgts = unsafe { opt_slice_from_ptr(target_idxs, n_targets) };
        let srcs = unsafe { opt_slice_from_ptr(source_idxs, n_sources) };
        let md = unsafe { cstr_to_str(mode, "mode")? };
        let mdl = unsafe { cstr_to_str(model, "model")? };
        let res = impact::gaussian_information_impact(&d, lg, tgts, srcs, md, mdl, "infinite")
            .map_err(err_comp)?;
        unsafe { copy_to_out(out_asymptotic, &res.asymptotic, "out_asymptotic") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_knn_asymptotic(
    data: *const f64,
    n_vars: usize,
    n_samples: usize,
    lags: *const usize,
    n_lags: usize,
    k: usize,
    target_idxs: *const usize,
    n_targets: usize,
    source_idxs: *const usize,
    n_sources: usize,
    mode: *const c_char,
    model: *const c_char,
    algorithm: usize,
    p: f64,
    out_asymptotic: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let d = unsafe { array2_from_ptr(data, n_vars, n_samples, "data")? };
        let lg = unsafe { slice_from_ptr(lags, n_lags, "lags")? };
        let tgts = unsafe { opt_slice_from_ptr(target_idxs, n_targets) };
        let srcs = unsafe { opt_slice_from_ptr(source_idxs, n_sources) };
        let md = unsafe { cstr_to_str(mode, "mode")? };
        let mdl = unsafe { cstr_to_str(model, "model")? };
        let res = impact::knn_information_impact(
            &d, lg, k, tgts, srcs, md, mdl, "infinite", algorithm, p,
        )
        .map_err(err_comp)?;
        unsafe { copy_to_out(out_asymptotic, &res.asymptotic, "out_asymptotic") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_neural_asymptotic(
    data: *const f64,
    n_samples: usize,
    n_vars: usize,
    lags: *const usize,
    n_lags: usize,
    target_idxs: *const usize,
    n_targets: usize,
    source_idxs: *const usize,
    n_sources: usize,
    mode: *const c_char,
    model: *const c_char,
    flow_cfg: *const nthwise_flow_config_t,
    train_cfg: *const nthwise_train_config_t,
    out_asymptotic: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let d = unsafe { array2_from_ptr(data, n_samples, n_vars, "data")? };
        let lg = unsafe { slice_from_ptr(lags, n_lags, "lags")? };
        let tgts = unsafe { opt_slice_from_ptr(target_idxs, n_targets) };
        let srcs = unsafe { opt_slice_from_ptr(source_idxs, n_sources) };
        let md = unsafe { cstr_to_str(mode, "mode")? };
        let mdl = unsafe { cstr_to_str(model, "model")? };
        let fc = resolve_flow_cfg(flow_cfg)?;
        let tc = resolve_train_cfg(train_cfg)?;
        let res =
            impact::neural_information_impact(&d, lg, tgts, srcs, md, mdl, "infinite", &fc, &tc)
                .map_err(err_comp)?;
        unsafe { copy_to_out(out_asymptotic, &res.asymptotic, "out_asymptotic") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_mixed_asymptotic(
    discrete_vars: *const i64,
    n_disc: usize,
    continuous_vars: *const f64,
    n_cont: usize,
    n_samples: usize,
    lags: *const usize,
    n_lags: usize,
    target_idxs: *const usize,
    n_targets: usize,
    source_idxs: *const usize,
    n_sources: usize,
    mode: *const c_char,
    model: *const c_char,
    continuous_estimator: *const c_char,
    k: usize,
    out_asymptotic: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        let dv = unsafe { array2_from_ptr(discrete_vars, n_disc, n_samples, "discrete_vars")? };
        let cv = unsafe { array2_from_ptr(continuous_vars, n_cont, n_samples, "continuous_vars")? };
        let lg = unsafe { slice_from_ptr(lags, n_lags, "lags")? };
        let tgts = unsafe { opt_slice_from_ptr(target_idxs, n_targets) };
        let srcs = unsafe { opt_slice_from_ptr(source_idxs, n_sources) };
        let md = unsafe { cstr_to_str(mode, "mode")? };
        let mdl = unsafe { cstr_to_str(model, "model")? };
        let est = unsafe { cstr_to_str(continuous_estimator, "continuous_estimator")? };
        let res = impact::mixed_information_impact(
            &dv, &cv, lg, tgts, srcs, md, mdl, "infinite", est, k,
        )
        .map_err(err_comp)?;
        unsafe { copy_to_out(out_asymptotic, &res.asymptotic, "out_asymptotic") }
    })
}
