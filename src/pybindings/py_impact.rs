use crate::impact::{self, DecayFit, InformationImpactResult, PartitionedImpactResult};
use crate::pybindings::err_to_py;
use crate::pybindings::py_neural::{parse_flow_cfg, parse_train_cfg};
use numpy::{PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, ToPyArray};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::borrow::Cow;

fn slice_1d<'a, T: Copy + numpy::Element>(arr: &'a PyReadonlyArray1<'_, T>) -> Cow<'a, [T]> {
    match arr.as_slice() {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(arr.as_array().to_vec()),
    }
}

fn decay_fit_to_py<'py>(py: Python<'py>, f: DecayFit) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("impact", f.impact)?;
    d.set_item("asymptotic", f.asymptotic)?;
    d.set_item("params", f.params.to_pyarray(py))?;
    d.set_item("fitted", f.fitted.to_pyarray(py))?;
    d.set_item("mse", f.mse)?;
    Ok(d)
}

fn impact_result_to_py<'py>(
    py: Python<'py>,
    r: InformationImpactResult,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("impact", r.impact.to_pyarray(py))?;
    d.set_item("asymptotic", r.asymptotic.to_pyarray(py))?;
    d.set_item("roles", r.roles.to_pyarray(py))?;
    d.set_item("mi_curves", r.mi_curves.to_pyarray(py))?;
    d.set_item("fitted_curves", r.fitted_curves.to_pyarray(py))?;
    d.set_item("mse", r.mse.to_pyarray(py))?;
    d.set_item("params", r.params)?;
    d.set_item("lags", r.lags.to_pyarray(py))?;
    Ok(d)
}

#[pyfunction]
fn fit_decay_curve<'py>(
    py: Python<'py>,
    lags: PyReadonlyArray1<f64>,
    values: PyReadonlyArray1<f64>,
    model: &str,
    horizon: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let l = slice_1d(&lags);
    let v = slice_1d(&values);
    let fit = impact::fit_decay_curve(&l, &v, model, horizon).map_err(err_to_py)?;
    decay_fit_to_py(py, fit)
}

#[pyfunction]
fn fit_information_decay_matrix<'py>(
    py: Python<'py>,
    mi_curves: PyReadonlyArray2<f64>,
    lags: PyReadonlyArray1<f64>,
    model: &str,
    horizon: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let l = slice_1d(&lags);
    let res = impact::fit_information_decay_matrix(
        &mi_curves.as_array(),
        &l,
        model,
        horizon,
    )
    .map_err(err_to_py)?;
    impact_result_to_py(py, res)
}

fn partitioned_impact_result_to_py<'py>(
    py: Python<'py>,
    r: PartitionedImpactResult,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("partitions", r.partitions.to_pyarray(py))?;
    d.set_item("impact", r.impact.to_pyarray(py))?;
    d.set_item("asymptotic", r.asymptotic.to_pyarray(py))?;
    d.set_item("roles", r.roles.to_pyarray(py))?;
    d.set_item("mi_curves", r.mi_curves.to_pyarray(py))?;
    d.set_item("fitted_curves", r.fitted_curves.to_pyarray(py))?;
    d.set_item("mse", r.mse.to_pyarray(py))?;
    d.set_item("lags", r.lags.to_pyarray(py))?;
    Ok(d)
}

#[pyfunction]
fn node_roles<'py>(
    py: Python<'py>,
    imp: PyReadonlyArray1<f64>,
    asym: PyReadonlyArray1<f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let iv = slice_1d(&imp);
    let av = slice_1d(&asym);
    let r = impact::node_roles(&iv, &av).map_err(err_to_py)?;
    Ok(r.to_pyarray(py))
}

#[pyfunction]
fn node_roles_partitioned<'py>(
    py: Python<'py>,
    imp: PyReadonlyArray2<f64>,
    asym: PyReadonlyArray2<f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let r = impact::node_roles_partitioned(&imp.as_array(), &asym.as_array()).map_err(err_to_py)?;
    Ok(r.to_pyarray(py))
}

#[pyfunction]
fn exact_markov_information_decay<'py>(
    py: Python<'py>,
    transition_matrix: PyReadonlyArray2<f64>,
    state_table: PyReadonlyArray2<i64>,
    initial_dist: Option<PyReadonlyArray1<f64>>,
    lags: Vec<usize>,
    mode: &str,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let init_cow = initial_dist.as_ref().map(slice_1d);
    let out = impact::exact_markov_information_decay(
        &transition_matrix.as_array(),
        &state_table.as_array(),
        init_cow.as_deref(),
        &lags,
        mode,
    )
    .map_err(err_to_py)?;
    Ok(out.to_pyarray(py))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn exact_markov_information_impact<'py>(
    py: Python<'py>,
    transition_matrix: PyReadonlyArray2<f64>,
    state_table: PyReadonlyArray2<i64>,
    initial_dist: Option<PyReadonlyArray1<f64>>,
    lags: Vec<usize>,
    mode: &str,
    model: &str,
    horizon: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let init_cow = initial_dist.as_ref().map(slice_1d);
    let res = impact::exact_markov_information_impact(
        &transition_matrix.as_array(),
        &state_table.as_array(),
        init_cow.as_deref(),
        &lags,
        mode,
        model,
        horizon,
    )
    .map_err(err_to_py)?;
    impact_result_to_py(py, res)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn exact_markov_partitioned_information_impact<'py>(
    py: Python<'py>,
    transition_matrix: PyReadonlyArray2<f64>,
    state_table: PyReadonlyArray2<i64>,
    partition: PyReadonlyArray1<i64>,
    initial_dist: Option<PyReadonlyArray1<f64>>,
    lags: Vec<usize>,
    mode: &str,
    model: &str,
    horizon: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let init_cow = initial_dist.as_ref().map(slice_1d);
    let part = slice_1d(&partition);
    let res = impact::exact_markov_partitioned_information_impact(
        &transition_matrix.as_array(),
        &state_table.as_array(),
        &part,
        init_cow.as_deref(),
        &lags,
        mode,
        model,
        horizon,
    )
    .map_err(err_to_py)?;
    partitioned_impact_result_to_py(py, res)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn discrete_partitioned_information_impact<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<i64>,
    partition: PyReadonlyArray1<i64>,
    lags: Vec<usize>,
    target_idxs: Option<Vec<usize>>,
    source_idxs: Option<Vec<usize>>,
    mode: &str,
    model: &str,
    horizon: &str,
    bias_correction: bool,
    min_samples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let part = slice_1d(&partition);
    let res = impact::discrete_partitioned_information_impact(
        &data.as_array(),
        &part,
        &lags,
        target_idxs.as_deref(),
        source_idxs.as_deref(),
        mode,
        model,
        horizon,
        bias_correction,
        min_samples,
    )
    .map_err(err_to_py)?;
    partitioned_impact_result_to_py(py, res)
}

#[pyfunction]
fn mutual_information_decay_from_conditional<'py>(
    py: Python<'py>,
    conditionals: Vec<PyReadonlyArray3<'py, f64>>,
    snapshot_probs: PyReadonlyArray1<f64>,
) -> PyResult<(Bound<'py, PyArray3<f64>>, Bound<'py, PyArray2<f64>>)> {
    let views: Vec<_> = conditionals.iter().map(|c| c.as_array()).collect();
    let probs = slice_1d(&snapshot_probs);
    let (px, mi) = impact::mutual_information_decay_from_conditional(
        &views,
        &probs,
    )
    .map_err(err_to_py)?;
    Ok((px.to_pyarray(py), mi.to_pyarray(py)))
}

#[pyfunction]
fn pt_bayescount(probs: PyReadonlyArray1<f64>, nt: usize) -> PyResult<f64> {
    let p = slice_1d(&probs);
    let count = impact::pt_bayescount(&p, nt);
    if !count.is_finite() {
        return Err(err_to_py(
            "Expected probabilities summing to one and a positive trial count.".into(),
        ));
    }
    Ok(count)
}

#[pyfunction]
fn panzeri_treves_decay_bias<'py>(
    py: Python<'py>,
    px: PyReadonlyArray3<f64>,
    conditionals: Vec<PyReadonlyArray3<'py, f64>>,
    repeats: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let views: Vec<_> = conditionals.iter().map(|c| c.as_array()).collect();
    let bias = impact::panzeri_treves_decay_bias(&px.as_array(), &views, repeats)
        .map_err(err_to_py)?;
    Ok(bias.to_pyarray(py))
}

#[pyfunction]
fn hellinger_distance_curve<'py>(
    py: Python<'py>,
    p1: PyReadonlyArray3<f64>,
    p2: PyReadonlyArray3<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let h = impact::hellinger_distance_curve(&p1.as_array(), &p2.as_array()).map_err(err_to_py)?;
    Ok(h.to_pyarray(py))
}

#[pyfunction]
fn causal_impact<'py>(
    py: Python<'py>,
    p_nudge: PyReadonlyArray3<f64>,
    p_ctrl: PyReadonlyArray3<f64>,
    lags: Option<PyReadonlyArray1<f64>>,
    model: &str,
    horizon: &str,
    bits: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let l_cow = lags.as_ref().map(slice_1d);
    let (fit, kl_per_node, kl_total) = impact::causal_impact(
        &p_nudge.as_array(),
        &p_ctrl.as_array(),
        l_cow.as_deref(),
        model,
        horizon,
        bits,
    )
    .map_err(err_to_py)?;
    let d = decay_fit_to_py(py, fit)?;
    d.set_item("kl_per_node", kl_per_node.to_pyarray(py))?;
    d.set_item("kl_total", kl_total.to_pyarray(py))?;
    Ok(d)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn discrete_information_decay<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<i64>,
    lags: Vec<usize>,
    target_idxs: Option<Vec<usize>>,
    source_idxs: Option<Vec<usize>>,
    mode: &str,
    bias_correction: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let out = impact::discrete_information_decay(
        &data.as_array(),
        &lags,
        target_idxs.as_deref(),
        source_idxs.as_deref(),
        mode,
        bias_correction,
    )
    .map_err(err_to_py)?;
    Ok(out.to_pyarray(py))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn discrete_information_impact<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<i64>,
    lags: Vec<usize>,
    target_idxs: Option<Vec<usize>>,
    source_idxs: Option<Vec<usize>>,
    mode: &str,
    model: &str,
    horizon: &str,
    bias_correction: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let res = impact::discrete_information_impact(
        &data.as_array(),
        &lags,
        target_idxs.as_deref(),
        source_idxs.as_deref(),
        mode,
        model,
        horizon,
        bias_correction,
    )
    .map_err(err_to_py)?;
    impact_result_to_py(py, res)
}

#[pyfunction]
fn gaussian_information_decay<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    lags: Vec<usize>,
    target_idxs: Option<Vec<usize>>,
    source_idxs: Option<Vec<usize>>,
    mode: &str,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let out = impact::gaussian_information_decay(
        &data.as_array(),
        &lags,
        target_idxs.as_deref(),
        source_idxs.as_deref(),
        mode,
    )
    .map_err(err_to_py)?;
    Ok(out.to_pyarray(py))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn gaussian_information_impact<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    lags: Vec<usize>,
    target_idxs: Option<Vec<usize>>,
    source_idxs: Option<Vec<usize>>,
    mode: &str,
    model: &str,
    horizon: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let res = impact::gaussian_information_impact(
        &data.as_array(),
        &lags,
        target_idxs.as_deref(),
        source_idxs.as_deref(),
        mode,
        model,
        horizon,
    )
    .map_err(err_to_py)?;
    impact_result_to_py(py, res)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn knn_information_decay<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    lags: Vec<usize>,
    k: usize,
    target_idxs: Option<Vec<usize>>,
    source_idxs: Option<Vec<usize>>,
    mode: &str,
    algorithm: usize,
    p: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let out = impact::knn_information_decay(
        &data.as_array(),
        &lags,
        k,
        target_idxs.as_deref(),
        source_idxs.as_deref(),
        mode,
        algorithm,
        p,
    )
    .map_err(err_to_py)?;
    Ok(out.to_pyarray(py))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn knn_information_impact<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    lags: Vec<usize>,
    k: usize,
    target_idxs: Option<Vec<usize>>,
    source_idxs: Option<Vec<usize>>,
    mode: &str,
    model: &str,
    horizon: &str,
    algorithm: usize,
    p: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let res = impact::knn_information_impact(
        &data.as_array(),
        &lags,
        k,
        target_idxs.as_deref(),
        source_idxs.as_deref(),
        mode,
        model,
        horizon,
        algorithm,
        p,
    )
    .map_err(err_to_py)?;
    impact_result_to_py(py, res)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn neural_information_decay<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    lags: Vec<usize>,
    target_idxs: Option<Vec<usize>>,
    source_idxs: Option<Vec<usize>>,
    mode: &str,
    flow_kwargs: Option<&Bound<'py, PyDict>>,
    train_kwargs: Option<&Bound<'py, PyDict>>,
    verbose: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let fc = parse_flow_cfg(flow_kwargs)?;
    let tc = parse_train_cfg(train_kwargs, verbose)?;
    let out = impact::neural_information_decay(
        &data.as_array(),
        &lags,
        target_idxs.as_deref(),
        source_idxs.as_deref(),
        mode,
        &fc,
        &tc,
    )
    .map_err(err_to_py)?;
    Ok(out.to_pyarray(py))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn neural_information_impact<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    lags: Vec<usize>,
    target_idxs: Option<Vec<usize>>,
    source_idxs: Option<Vec<usize>>,
    mode: &str,
    model: &str,
    horizon: &str,
    flow_kwargs: Option<&Bound<'py, PyDict>>,
    train_kwargs: Option<&Bound<'py, PyDict>>,
    verbose: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let fc = parse_flow_cfg(flow_kwargs)?;
    let tc = parse_train_cfg(train_kwargs, verbose)?;
    let res = impact::neural_information_impact(
        &data.as_array(),
        &lags,
        target_idxs.as_deref(),
        source_idxs.as_deref(),
        mode,
        model,
        horizon,
        &fc,
        &tc,
    )
    .map_err(err_to_py)?;
    impact_result_to_py(py, res)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn mixed_information_decay<'py>(
    py: Python<'py>,
    discrete_vars: PyReadonlyArray2<i64>,
    continuous_vars: PyReadonlyArray2<f64>,
    lags: Vec<usize>,
    target_idxs: Option<Vec<usize>>,
    source_idxs: Option<Vec<usize>>,
    mode: &str,
    continuous_estimator: &str,
    k: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let out = impact::mixed_information_decay(
        &discrete_vars.as_array(),
        &continuous_vars.as_array(),
        &lags,
        target_idxs.as_deref(),
        source_idxs.as_deref(),
        mode,
        continuous_estimator,
        k,
    )
    .map_err(err_to_py)?;
    Ok(out.to_pyarray(py))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn mixed_information_impact<'py>(
    py: Python<'py>,
    discrete_vars: PyReadonlyArray2<i64>,
    continuous_vars: PyReadonlyArray2<f64>,
    lags: Vec<usize>,
    target_idxs: Option<Vec<usize>>,
    source_idxs: Option<Vec<usize>>,
    mode: &str,
    model: &str,
    horizon: &str,
    continuous_estimator: &str,
    k: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let res = impact::mixed_information_impact(
        &discrete_vars.as_array(),
        &continuous_vars.as_array(),
        &lags,
        target_idxs.as_deref(),
        source_idxs.as_deref(),
        mode,
        model,
        horizon,
        continuous_estimator,
        k,
    )
    .map_err(err_to_py)?;
    impact_result_to_py(py, res)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fit_decay_curve, m)?)?;
    m.add_function(wrap_pyfunction!(fit_information_decay_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(node_roles, m)?)?;
    m.add_function(wrap_pyfunction!(node_roles_partitioned, m)?)?;
    m.add_function(wrap_pyfunction!(exact_markov_information_decay, m)?)?;
    m.add_function(wrap_pyfunction!(exact_markov_information_impact, m)?)?;
    m.add_function(wrap_pyfunction!(exact_markov_partitioned_information_impact, m)?)?;
    m.add_function(wrap_pyfunction!(discrete_partitioned_information_impact, m)?)?;
    m.add_function(wrap_pyfunction!(mutual_information_decay_from_conditional, m)?)?;
    m.add_function(wrap_pyfunction!(pt_bayescount, m)?)?;
    m.add_function(wrap_pyfunction!(panzeri_treves_decay_bias, m)?)?;
    m.add_function(wrap_pyfunction!(hellinger_distance_curve, m)?)?;
    m.add_function(wrap_pyfunction!(causal_impact, m)?)?;
    m.add_function(wrap_pyfunction!(discrete_information_decay, m)?)?;
    m.add_function(wrap_pyfunction!(discrete_information_impact, m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_information_decay, m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_information_impact, m)?)?;
    m.add_function(wrap_pyfunction!(knn_information_decay, m)?)?;
    m.add_function(wrap_pyfunction!(knn_information_impact, m)?)?;
    m.add_function(wrap_pyfunction!(neural_information_decay, m)?)?;
    m.add_function(wrap_pyfunction!(neural_information_impact, m)?)?;
    m.add_function(wrap_pyfunction!(mixed_information_decay, m)?)?;
    m.add_function(wrap_pyfunction!(mixed_information_impact, m)?)?;
    Ok(())
}
