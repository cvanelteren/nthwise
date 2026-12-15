use crate::gaussian::{ContinuousPhiIdOutput, ContinuousPidOutput};
use crate::neural::{self, FlowConfig, NormalizingFlow, TrainConfig};
use crate::pybindings::{atom_to_py, err_to_py, idep_to_py, product_atom_to_py};
use numpy::{PyArray1, PyArray2, PyReadonlyArray2, ToPyArray};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

#[pyclass(name = "NormalizingFlow", from_py_object)]
#[derive(Clone)]
pub struct PyNormalizingFlow {
    pub inner: NormalizingFlow,
}

fn check_flow_config(cfg: &FlowConfig) -> PyResult<()> {
    if cfg.hidden_features == 0 || cfg.dropout_probability != 0.0 {
        return Err(err_to_py(
            "Use positive hidden_features and dropout_probability=0. Flow dropout is unsupported"
                .into(),
        ));
    }
    Ok(())
}

fn check_training(cfg: &TrainConfig) -> PyResult<()> {
    if cfg.batch_size == 0
        || !cfg.lr.is_finite()
        || cfg.lr < 0.0
        || !cfg.weight_decay.is_finite()
        || cfg.weight_decay < 0.0
        || !cfg.convergence_threshold.is_finite()
        || cfg.convergence_threshold < 0.0
        || !(0.0..=1.0).contains(&cfg.alpha)
    {
        return Err(err_to_py("Invalid flow training parameters".into()));
    }
    Ok(())
}

fn check_context(
    flow: &NormalizingFlow,
    n: usize,
    context: Option<&PyReadonlyArray2<f64>>,
) -> PyResult<()> {
    let valid = match context {
        None => flow.dim_context == 0,
        Some(c) => c.as_array().dim() == (n, flow.dim_context)
            && c.as_array().iter().all(|v| v.is_finite()),
    };
    if !valid {
        return Err(err_to_py(format!(
            "Expected finite context of shape ({n}, {})",
            flow.dim_context
        )));
    }
    Ok(())
}

fn check_flow_data(
    flow: &NormalizingFlow,
    data: &PyReadonlyArray2<f64>,
    context: Option<&PyReadonlyArray2<f64>>,
) -> PyResult<()> {
    let a = data.as_array();
    if a.nrows() == 0 || a.ncols() != flow.dim || a.iter().any(|v| !v.is_finite()) {
        return Err(err_to_py(format!(
            "Expected nonempty finite data with {} columns",
            flow.dim
        )));
    }
    check_context(flow, a.nrows(), context)
}

fn check_columns(
    data: &PyReadonlyArray2<f64>,
    eval: Option<&PyReadonlyArray2<f64>>,
    groups: &[&[usize]],
) -> PyResult<()> {
    check_columns_opt(data, eval, groups, true)
}

fn check_columns_opt(
    data: &PyReadonlyArray2<f64>,
    eval: Option<&PyReadonlyArray2<f64>>,
    groups: &[&[usize]],
    require_first_nonempty: bool,
) -> PyResult<()> {
    let a = data.as_array();
    let d = a.ncols();
    if a.nrows() == 0 || a.iter().any(|v| !v.is_finite()) {
        return Err(err_to_py(
            "Flows require nonempty, finite training data".into(),
        ));
    }
    if let Some(x) = eval {
        let xa = x.as_array();
        if xa.nrows() == 0 || xa.ncols() != d || xa.iter().any(|v| !v.is_finite()) {
            return Err(err_to_py(
                "Flows require nonempty, finite evaluation data matching training columns".into(),
            ));
        }
    }
    let mut seen = vec![false; d];
    for group in groups {
        for &i in *group {
            if i >= d || seen[i] {
                return Err(err_to_py("Select distinct, in-range flow columns".into()));
            }
            seen[i] = true;
        }
    }
    if d == 0 || (require_first_nonempty && groups.first().is_some_and(|s| s.is_empty())) {
        return Err(err_to_py(
            "Select variables and supply matching training and evaluation columns".into(),
        ));
    }
    Ok(())
}

#[pymethods]
impl PyNormalizingFlow {
    #[new]
    #[pyo3(signature = (dim, dim_context=0, num_layers=3, hidden_features=32, dropout_probability=0.0, seed=0))]
    fn new(
        dim: usize,
        dim_context: usize,
        num_layers: usize,
        hidden_features: usize,
        dropout_probability: f64,
        seed: u64,
    ) -> PyResult<Self> {
        if dim == 0 {
            return Err(err_to_py("dim must be positive".into()));
        }
        let cfg = FlowConfig {
            num_layers,
            hidden_features,
            dropout_probability,
            seed,
        };
        check_flow_config(&cfg)?;
        Ok(Self {
            inner: NormalizingFlow::new(dim, dim_context, &cfg),
        })
    }

    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim
    }

    #[getter]
    fn dim_context(&self) -> usize {
        self.inner.dim_context
    }

    fn eval(&self) {}

    fn train_mode(&self) {}

    #[pyo3(signature = (data, context=None, batch_size=256, lr=5e-3, num_epochs=60, weight_decay=1e-5, convergence_threshold=0.0, alpha=0.1, verbose=false, seed=0))]
    #[allow(clippy::too_many_arguments)]
    fn fit(
        &mut self,
        data: PyReadonlyArray2<f64>,
        context: Option<PyReadonlyArray2<f64>>,
        batch_size: usize,
        lr: f64,
        num_epochs: usize,
        weight_decay: f64,
        convergence_threshold: f64,
        alpha: f64,
        verbose: bool,
        seed: u64,
    ) -> PyResult<()> {
        check_flow_data(&self.inner, &data, context.as_ref())?;
        let cfg = TrainConfig {
            batch_size,
            lr,
            num_epochs,
            weight_decay,
            convergence_threshold,
            alpha,
            verbose,
            seed,
        };
        check_training(&cfg)?;
        let c_view = context.as_ref().map(|c| c.as_array());
        self.inner.train(&data.as_array(), c_view.as_ref(), &cfg);
        Ok(())
    }

    #[pyo3(signature = (data, context=None))]
    fn log_prob<'py>(
        &self,
        py: Python<'py>,
        data: PyReadonlyArray2<f64>,
        context: Option<PyReadonlyArray2<f64>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        check_flow_data(&self.inner, &data, context.as_ref())?;
        let c_view = context.as_ref().map(|c| c.as_array());
        Ok(self
            .inner
            .log_prob(&data.as_array(), c_view.as_ref())
            .to_pyarray(py))
    }

    #[pyo3(signature = (data, context=None))]
    fn evaluate<'py>(
        &self,
        py: Python<'py>,
        data: PyReadonlyArray2<f64>,
        context: Option<PyReadonlyArray2<f64>>,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
        check_flow_data(&self.inner, &data, context.as_ref())?;
        let c_view = context.as_ref().map(|c| c.as_array());
        let (ptw, avg) = self.inner.evaluate(&data.as_array(), c_view.as_ref());
        Ok((ptw.to_pyarray(py), avg))
    }

    #[pyo3(signature = (n_samples, context=None, seed=0))]
    fn sample<'py>(
        &self,
        py: Python<'py>,
        n_samples: usize,
        context: Option<PyReadonlyArray2<f64>>,
        seed: u64,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        check_context(&self.inner, n_samples, context.as_ref())?;
        let c_view = context.as_ref().map(|c| c.as_array());
        Ok(self
            .inner
            .sample(n_samples, c_view.as_ref(), seed)
            .to_pyarray(py))
    }
}

pub(crate) fn parse_flow_cfg(d: Option<&Bound<'_, PyDict>>) -> PyResult<FlowConfig> {
    let mut cfg = FlowConfig::default();
    if let Some(dict) = d {
        for (k, v) in dict.iter() {
            let key: String = k.extract()?;
            match key.as_str() {
                "num_layers" => cfg.num_layers = v.extract()?,
                "hidden_features" => cfg.hidden_features = v.extract()?,
                "dropout_probability" => cfg.dropout_probability = v.extract()?,
                "seed" => cfg.seed = v.extract()?,
                _ => {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "Unknown flow_kwargs key '{key}'. Expected one of: num_layers, hidden_features, dropout_probability, seed."
                    )));
                }
            }
        }
    }
    check_flow_config(&cfg)?;
    Ok(cfg)
}

pub(crate) fn parse_train_cfg(d: Option<&Bound<'_, PyDict>>, verbose: bool) -> PyResult<TrainConfig> {
    let mut cfg = TrainConfig::default();
    cfg.verbose = verbose;
    if let Some(dict) = d {
        for (k, v) in dict.iter() {
            let key: String = k.extract()?;
            match key.as_str() {
                "batch_size" => cfg.batch_size = v.extract()?,
                "lr" => cfg.lr = v.extract()?,
                "num_epochs" | "epochs" => cfg.num_epochs = v.extract()?,
                "weight_decay" => cfg.weight_decay = v.extract()?,
                "convergence_threshold" => cfg.convergence_threshold = v.extract()?,
                "alpha" => cfg.alpha = v.extract()?,
                "seed" => cfg.seed = v.extract()?,
                _ => {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "Unknown train_kwargs key '{key}'. Expected one of: batch_size, lr, num_epochs, epochs, weight_decay, convergence_threshold, alpha, seed."
                    )));
                }
            }
        }
    }
    check_training(&cfg)?;
    Ok(cfg)
}

#[pyfunction]
fn differential_entropy<'py>(
    py: Python<'py>,
    idxs: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    data_test: Option<PyReadonlyArray2<f64>>,
    flow_kwargs: Option<&Bound<'py, PyDict>>,
    train_kwargs: Option<&Bound<'py, PyDict>>,
    verbose: bool,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64, PyNormalizingFlow)> {
    check_columns(&data, data_test.as_ref(), &[&idxs])?;
    let fc = parse_flow_cfg(flow_kwargs)?;
    let tc = parse_train_cfg(train_kwargs, verbose)?;
    let dt = data_test.as_ref().map(|d| d.as_array());
    let (ptw, avg, flow) =
        neural::differential_entropy(&idxs, &data.as_array(), dt.as_ref(), &fc, &tc);
    Ok((ptw.to_pyarray(py), avg, PyNormalizingFlow { inner: flow }))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn conditional_entropy<'py>(
    py: Python<'py>,
    idxs_x: Vec<usize>,
    idxs_y: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    data_test: Option<PyReadonlyArray2<f64>>,
    flow_kwargs: Option<&Bound<'py, PyDict>>,
    train_kwargs: Option<&Bound<'py, PyDict>>,
    verbose: bool,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64, PyNormalizingFlow)> {
    check_columns(&data, data_test.as_ref(), &[&idxs_x, &idxs_y])?;
    let fc = parse_flow_cfg(flow_kwargs)?;
    let tc = parse_train_cfg(train_kwargs, verbose)?;
    let dt = data_test.as_ref().map(|d| d.as_array());
    let (ptw, avg, flow) =
        neural::conditional_entropy(&idxs_x, &idxs_y, &data.as_array(), dt.as_ref(), &fc, &tc);
    Ok((ptw.to_pyarray(py), avg, PyNormalizingFlow { inner: flow }))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn mutual_information<'py>(
    py: Python<'py>,
    idxs_x: Vec<usize>,
    idxs_y: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    data_test: Option<PyReadonlyArray2<f64>>,
    flow_kwargs: Option<&Bound<'py, PyDict>>,
    train_kwargs: Option<&Bound<'py, PyDict>>,
    verbose: bool,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    check_columns_opt(&data, data_test.as_ref(), &[&idxs_x, &idxs_y], false)?;
    let fc = parse_flow_cfg(flow_kwargs)?;
    let tc = parse_train_cfg(train_kwargs, verbose)?;
    let dt = data_test.as_ref().map(|d| d.as_array());
    let (ptw, avg) =
        neural::mutual_information(&idxs_x, &idxs_y, &data.as_array(), dt.as_ref(), &fc, &tc);
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn conditional_mutual_information<'py>(
    py: Python<'py>,
    idxs_x: Vec<usize>,
    idxs_y: Vec<usize>,
    idxs_z: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    data_test: Option<PyReadonlyArray2<f64>>,
    flow_kwargs: Option<&Bound<'py, PyDict>>,
    train_kwargs: Option<&Bound<'py, PyDict>>,
    verbose: bool,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    check_columns_opt(
        &data,
        data_test.as_ref(),
        &[&idxs_x, &idxs_y, &idxs_z],
        false,
    )?;
    let fc = parse_flow_cfg(flow_kwargs)?;
    let tc = parse_train_cfg(train_kwargs, verbose)?;
    let dt = data_test.as_ref().map(|d| d.as_array());
    let (ptw, avg) = neural::conditional_mutual_information(
        &idxs_x,
        &idxs_y,
        &idxs_z,
        &data.as_array(),
        dt.as_ref(),
        &fc,
        &tc,
    );
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
fn kullback_leibler_divergence<'py>(
    py: Python<'py>,
    flow_posterior: &PyNormalizingFlow,
    flow_prior: &PyNormalizingFlow,
    n_samples: usize,
    seed: u64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    let (ptw, avg) = neural::kullback_leibler_divergence(
        &flow_posterior.inner,
        &flow_prior.inner,
        n_samples,
        seed,
    )
    .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
fn total_correlation<'py>(
    py: Python<'py>,
    idxs: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    data_test: Option<PyReadonlyArray2<f64>>,
    flow_kwargs: Option<&Bound<'py, PyDict>>,
    train_kwargs: Option<&Bound<'py, PyDict>>,
    verbose: bool,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    check_columns(&data, data_test.as_ref(), &[&idxs])?;
    let fc = parse_flow_cfg(flow_kwargs)?;
    let tc = parse_train_cfg(train_kwargs, verbose)?;
    let dt = data_test.as_ref().map(|d| d.as_array());
    let (ptw, avg) = neural::total_correlation(&idxs, &data.as_array(), dt.as_ref(), &fc, &tc);
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
fn higher_order_information<'py>(
    py: Python<'py>,
    idxs: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    data_test: Option<PyReadonlyArray2<f64>>,
    flow_kwargs: Option<&Bound<'py, PyDict>>,
    train_kwargs: Option<&Bound<'py, PyDict>>,
    verbose: bool,
) -> PyResult<Bound<'py, PyDict>> {
    check_columns(&data, data_test.as_ref(), &[&idxs])?;
    let fc = parse_flow_cfg(flow_kwargs)?;
    let tc = parse_train_cfg(train_kwargs, verbose)?;
    let dt = data_test.as_ref().map(|d| d.as_array());
    let r = neural::higher_order_information(&idxs, &data.as_array(), dt.as_ref(), &fc, &tc);
    let out = PyDict::new(py);
    for (name, ptw, avg) in [
        ("sinfo", r.sinfo_ptw, r.sinfo_avg),
        ("dtc", r.dtc_ptw, r.dtc_avg),
        ("oinfo", r.oinfo_ptw, r.oinfo_avg),
        ("tc", r.tc_ptw, r.tc_avg),
    ] {
        let sub = PyDict::new(py);
        sub.set_item("ptw", ptw.to_pyarray(py))?;
        sub.set_item("avg", avg)?;
        out.set_item(name, sub)?;
    }
    Ok(out)
}

#[pyfunction]
fn dual_total_correlation<'py>(
    py: Python<'py>,
    idxs: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    data_test: Option<PyReadonlyArray2<f64>>,
    flow_kwargs: Option<&Bound<'py, PyDict>>,
    train_kwargs: Option<&Bound<'py, PyDict>>,
    verbose: bool,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    check_columns(&data, data_test.as_ref(), &[&idxs])?;
    let fc = parse_flow_cfg(flow_kwargs)?;
    let tc = parse_train_cfg(train_kwargs, verbose)?;
    let dt = data_test.as_ref().map(|d| d.as_array());
    let (ptw, avg) =
        neural::dual_total_correlation(&idxs, &data.as_array(), dt.as_ref(), &fc, &tc);
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
fn s_information<'py>(
    py: Python<'py>,
    idxs: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    data_test: Option<PyReadonlyArray2<f64>>,
    flow_kwargs: Option<&Bound<'py, PyDict>>,
    train_kwargs: Option<&Bound<'py, PyDict>>,
    verbose: bool,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    check_columns(&data, data_test.as_ref(), &[&idxs])?;
    let fc = parse_flow_cfg(flow_kwargs)?;
    let tc = parse_train_cfg(train_kwargs, verbose)?;
    let dt = data_test.as_ref().map(|d| d.as_array());
    let (ptw, avg) = neural::s_information(&idxs, &data.as_array(), dt.as_ref(), &fc, &tc);
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
fn o_information<'py>(
    py: Python<'py>,
    idxs: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    data_test: Option<PyReadonlyArray2<f64>>,
    flow_kwargs: Option<&Bound<'py, PyDict>>,
    train_kwargs: Option<&Bound<'py, PyDict>>,
    verbose: bool,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    check_columns(&data, data_test.as_ref(), &[&idxs])?;
    let fc = parse_flow_cfg(flow_kwargs)?;
    let tc = parse_train_cfg(train_kwargs, verbose)?;
    let dt = data_test.as_ref().map(|d| d.as_array());
    let (ptw, avg) = neural::o_information(&idxs, &data.as_array(), dt.as_ref(), &fc, &tc);
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
fn description_complexity<'py>(
    py: Python<'py>,
    idxs: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    data_test: Option<PyReadonlyArray2<f64>>,
    flow_kwargs: Option<&Bound<'py, PyDict>>,
    train_kwargs: Option<&Bound<'py, PyDict>>,
    verbose: bool,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    check_columns(&data, data_test.as_ref(), &[&idxs])?;
    let fc = parse_flow_cfg(flow_kwargs)?;
    let tc = parse_train_cfg(train_kwargs, verbose)?;
    let dt = data_test.as_ref().map(|d| d.as_array());
    let (ptw, avg) =
        neural::description_complexity(&idxs, &data.as_array(), dt.as_ref(), &fc, &tc);
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
fn co_information<'py>(
    py: Python<'py>,
    idxs: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    data_test: Option<PyReadonlyArray2<f64>>,
    flow_kwargs: Option<&Bound<'py, PyDict>>,
    train_kwargs: Option<&Bound<'py, PyDict>>,
    verbose: bool,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    crate::core_math::check_subset_size(idxs.len(), None).map_err(err_to_py)?;
    check_columns(&data, data_test.as_ref(), &[&idxs])?;
    let fc = parse_flow_cfg(flow_kwargs)?;
    let tc = parse_train_cfg(train_kwargs, verbose)?;
    let dt = data_test.as_ref().map(|d| d.as_array());
    let (ptw, avg) = neural::co_information(&idxs, &data.as_array(), dt.as_ref(), &fc, &tc);
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn tse_complexity(
    idxs: Vec<usize>,
    num_samples: usize,
    data: PyReadonlyArray2<f64>,
    data_test: Option<PyReadonlyArray2<f64>>,
    flow_kwargs: Option<&Bound<'_, PyDict>>,
    train_kwargs: Option<&Bound<'_, PyDict>>,
    seed: u64,
    verbose: bool,
) -> PyResult<f64> {
    check_columns(&data, data_test.as_ref(), &[&idxs])?;
    if num_samples == 0 {
        return Err(err_to_py("num_samples must be positive".into()));
    }
    let fc = parse_flow_cfg(flow_kwargs)?;
    let tc = parse_train_cfg(train_kwargs, verbose)?;
    let dt = data_test.as_ref().map(|d| d.as_array());
    Ok(neural::tse_complexity(
        &idxs,
        num_samples,
        &data.as_array(),
        dt.as_ref(),
        &fc,
        &tc,
        seed,
    ))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn connected_information(
    idxs: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    data_test: Option<PyReadonlyArray2<f64>>,
    maximum_order: Option<usize>,
    flow_kwargs: Option<&Bound<'_, PyDict>>,
    train_kwargs: Option<&Bound<'_, PyDict>>,
    n_flow_samples: usize,
    n_bins: Option<usize>,
    seed: u64,
    verbose: bool,
) -> PyResult<Vec<f64>> {
    check_columns(&data, data_test.as_ref(), &[&idxs])?;
    let fc = parse_flow_cfg(flow_kwargs)?;
    let tc = parse_train_cfg(train_kwargs, verbose)?;
    let dt = data_test.as_ref().map(|d| d.as_array());
    neural::connected_information(
        &idxs,
        &data.as_array(),
        dt.as_ref(),
        maximum_order,
        &fc,
        &tc,
        n_flow_samples,
        n_bins,
        seed,
    )
    .map_err(err_to_py)
}

#[pyfunction]
fn partial_entropy_decomposition<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    inputs: Option<Vec<usize>>,
    data_test: Option<PyReadonlyArray2<f64>>,
    flow_kwargs: Option<&Bound<'py, PyDict>>,
    train_kwargs: Option<&Bound<'py, PyDict>>,
    verbose: bool,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    check_columns(&data, data_test.as_ref(), &[])?;
    if let Some(cols) = &inputs {
        check_columns(&data, None, &[cols])?;
    }
    let fc = parse_flow_cfg(flow_kwargs)?;
    let tc = parse_train_cfg(train_kwargs, verbose)?;
    let dt = data_test.as_ref().map(|d| d.as_array());
    let (ptw, avg) = neural::partial_entropy_decomposition(
        &data.as_array(),
        inputs.as_deref(),
        dt.as_ref(),
        &fc,
        &tc,
    )
    .map_err(err_to_py)?;
    let ptw_py = PyDict::new(py);
    for (a, arr) in ptw {
        ptw_py.set_item(atom_to_py(py, &a)?, arr.to_pyarray(py))?;
    }
    let avg_py = PyDict::new(py);
    for (a, v) in avg {
        avg_py.set_item(atom_to_py(py, &a)?, v)?;
    }
    Ok((ptw_py, avg_py))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn partial_information_decomposition<'py>(
    py: Python<'py>,
    inputs: Vec<usize>,
    target: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    data_test: Option<PyReadonlyArray2<f64>>,
    redundancy_function: &str,
    flow_kwargs: Option<&Bound<'py, PyDict>>,
    train_kwargs: Option<&Bound<'py, PyDict>>,
    verbose: bool,
) -> PyResult<Py<PyAny>> {
    check_columns(&data, data_test.as_ref(), &[&inputs, &target])?;
    let fc = parse_flow_cfg(flow_kwargs)?;
    let tc = parse_train_cfg(train_kwargs, verbose)?;
    let dt = data_test.as_ref().map(|d| d.as_array());
    let out = neural::partial_information_decomposition(
        &inputs,
        &target,
        &data.as_array(),
        dt.as_ref(),
        redundancy_function,
        &fc,
        &tc,
    )
    .map_err(err_to_py)?;
    match out {
        ContinuousPidOutput::Mmi(avg) => {
            let avg_py = PyDict::new(py);
            for (a, v) in avg {
                avg_py.set_item(atom_to_py(py, &a)?, v)?;
            }
            Ok(avg_py.into_any().unbind())
        }
        ContinuousPidOutput::Ipm(ptw, avg) => {
            let ptw_py = PyDict::new(py);
            for (a, arr) in ptw {
                let flat = arr.row(0).to_owned();
                ptw_py.set_item(atom_to_py(py, &a)?, flat.to_pyarray(py))?;
            }
            let avg_py = PyDict::new(py);
            for (a, v) in avg {
                avg_py.set_item(atom_to_py(py, &a)?, v)?;
            }
            Ok(PyTuple::new(py, [ptw_py.into_any(), avg_py.into_any()])?
                .into_any()
                .unbind())
        }
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn integrated_information_decomposition<'py>(
    py: Python<'py>,
    inputs: Vec<usize>,
    target: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    data_test: Option<PyReadonlyArray2<f64>>,
    redundancy_function: &str,
    flow_kwargs: Option<&Bound<'py, PyDict>>,
    train_kwargs: Option<&Bound<'py, PyDict>>,
    verbose: bool,
) -> PyResult<Py<PyAny>> {
    check_columns(&data, data_test.as_ref(), &[&inputs, &target])?;
    let fc = parse_flow_cfg(flow_kwargs)?;
    let tc = parse_train_cfg(train_kwargs, verbose)?;
    let dt = data_test.as_ref().map(|d| d.as_array());
    let out = neural::integrated_information_decomposition(
        &inputs,
        &target,
        &data.as_array(),
        dt.as_ref(),
        redundancy_function,
        &fc,
        &tc,
    )
    .map_err(err_to_py)?;
    match out {
        ContinuousPhiIdOutput::Mmi(avg) => {
            let avg_py = PyDict::new(py);
            for (a, v) in avg {
                avg_py.set_item(product_atom_to_py(py, &a)?, v)?;
            }
            Ok(avg_py.into_any().unbind())
        }
        ContinuousPhiIdOutput::Ipm(ptw, avg) => {
            let ptw_py = PyDict::new(py);
            for (a, arr) in ptw {
                let flat = arr.row(0).to_owned();
                ptw_py.set_item(product_atom_to_py(py, &a)?, flat.to_pyarray(py))?;
            }
            let avg_py = PyDict::new(py);
            for (a, v) in avg {
                avg_py.set_item(product_atom_to_py(py, &a)?, v)?;
            }
            Ok(PyTuple::new(py, [ptw_py.into_any(), avg_py.into_any()])?
                .into_any()
                .unbind())
        }
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn generalized_information_decomposition<'py>(
    py: Python<'py>,
    inputs: Vec<usize>,
    data_posterior: PyReadonlyArray2<f64>,
    data_prior: PyReadonlyArray2<f64>,
    data_eval: Option<PyReadonlyArray2<f64>>,
    flow_kwargs: Option<&Bound<'py, PyDict>>,
    train_kwargs: Option<&Bound<'py, PyDict>>,
    verbose: bool,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    check_columns(&data_posterior, data_eval.as_ref(), &[&inputs])?;
    check_columns(&data_prior, Some(&data_posterior), &[&inputs])?;
    let fc = parse_flow_cfg(flow_kwargs)?;
    let tc = parse_train_cfg(train_kwargs, verbose)?;
    let de = data_eval.as_ref().map(|d| d.as_array());
    let (ptw, avg) = neural::generalized_information_decomposition(
        &inputs,
        &data_posterior.as_array(),
        &data_prior.as_array(),
        de.as_ref(),
        &fc,
        &tc,
    )
    .map_err(err_to_py)?;
    let ptw_py = PyDict::new(py);
    for (a, arr) in ptw {
        ptw_py.set_item(atom_to_py(py, &a)?, arr.to_pyarray(py))?;
    }
    let avg_py = PyDict::new(py);
    for (a, v) in avg {
        avg_py.set_item(atom_to_py(py, &a)?, v)?;
    }
    Ok((ptw_py, avg_py))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn idep_partial_information_decomposition<'py>(
    py: Python<'py>,
    input_0: Vec<usize>,
    input_1: Vec<usize>,
    target: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    data_test: Option<PyReadonlyArray2<f64>>,
    flow_kwargs: Option<&Bound<'py, PyDict>>,
    train_kwargs: Option<&Bound<'py, PyDict>>,
    n_bins: Option<usize>,
    seed: u64,
    verbose: bool,
) -> PyResult<Bound<'py, PyDict>> {
    check_columns(&data, data_test.as_ref(), &[&input_0, &input_1, &target])?;
    let fc = parse_flow_cfg(flow_kwargs)?;
    let tc = parse_train_cfg(train_kwargs, verbose)?;
    let dt = data_test.as_ref().map(|d| d.as_array());
    let res = neural::idep_partial_information_decomposition(
        &input_0,
        &input_1,
        &target,
        &data.as_array(),
        dt.as_ref(),
        &fc,
        &tc,
        n_bins,
        seed,
    )
    .map_err(err_to_py)?;
    idep_to_py(py, res)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn alpha_synergistic_entropy<'py>(
    py: Python<'py>,
    idxs: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    data_test: Option<PyReadonlyArray2<f64>>,
    alpha: usize,
    num_samples: Option<usize>,
    definition: &str,
    flow_kwargs: Option<&Bound<'py, PyDict>>,
    train_kwargs: Option<&Bound<'py, PyDict>>,
    seed: u64,
    verbose: bool,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    check_columns(&data, data_test.as_ref(), &[&idxs])?;
    let fc = parse_flow_cfg(flow_kwargs)?;
    let tc = parse_train_cfg(train_kwargs, verbose)?;
    let dt = data_test.as_ref().map(|d| d.as_array());
    let (ptw, avg) = neural::alpha_synergistic_entropy(
        &idxs,
        &data.as_array(),
        dt.as_ref(),
        alpha,
        num_samples,
        definition,
        &fc,
        &tc,
        seed,
    )
    .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn partial_entropy_spectra<'py>(
    py: Python<'py>,
    idxs: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    data_test: Option<PyReadonlyArray2<f64>>,
    num_samples: Option<usize>,
    definition: &str,
    flow_kwargs: Option<&Bound<'py, PyDict>>,
    train_kwargs: Option<&Bound<'py, PyDict>>,
    seed: u64,
    verbose: bool,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Vec<f64>)> {
    check_columns(&data, data_test.as_ref(), &[&idxs])?;
    let fc = parse_flow_cfg(flow_kwargs)?;
    let tc = parse_train_cfg(train_kwargs, verbose)?;
    let dt = data_test.as_ref().map(|d| d.as_array());
    let (ptw, avg) = neural::partial_entropy_spectra(
        &idxs,
        &data.as_array(),
        dt.as_ref(),
        num_samples,
        definition,
        &fc,
        &tc,
        seed,
    )
    .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn partial_kullback_leibler_spectra<'py>(
    py: Python<'py>,
    idxs: Vec<usize>,
    data_posterior: PyReadonlyArray2<f64>,
    data_prior: PyReadonlyArray2<f64>,
    data_eval: Option<PyReadonlyArray2<f64>>,
    num_samples: Option<usize>,
    definition: &str,
    flow_kwargs: Option<&Bound<'py, PyDict>>,
    train_kwargs: Option<&Bound<'py, PyDict>>,
    seed: u64,
    verbose: bool,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Vec<f64>)> {
    check_columns(&data_posterior, data_eval.as_ref(), &[&idxs])?;
    check_columns(&data_prior, Some(&data_posterior), &[&idxs])?;
    let fc = parse_flow_cfg(flow_kwargs)?;
    let tc = parse_train_cfg(train_kwargs, verbose)?;
    let de = data_eval.as_ref().map(|d| d.as_array());
    let (ptw, avg) = neural::partial_kullback_leibler_spectra(
        &idxs,
        &data_posterior.as_array(),
        &data_prior.as_array(),
        de.as_ref(),
        num_samples,
        definition,
        &fc,
        &tc,
        seed,
    )
    .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn partial_total_correlation_spectra<'py>(
    py: Python<'py>,
    idxs: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    data_test: Option<PyReadonlyArray2<f64>>,
    num_samples: Option<usize>,
    definition: &str,
    flow_kwargs: Option<&Bound<'py, PyDict>>,
    train_kwargs: Option<&Bound<'py, PyDict>>,
    seed: u64,
    verbose: bool,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Vec<f64>)> {
    check_columns(&data, data_test.as_ref(), &[&idxs])?;
    let fc = parse_flow_cfg(flow_kwargs)?;
    let tc = parse_train_cfg(train_kwargs, verbose)?;
    let dt = data_test.as_ref().map(|d| d.as_array());
    let (ptw, avg) = neural::partial_total_correlation_spectra(
        &idxs,
        &data.as_array(),
        dt.as_ref(),
        num_samples,
        definition,
        &fc,
        &tc,
        seed,
    )
    .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn partial_information_spectra<'py>(
    py: Python<'py>,
    inputs: Vec<usize>,
    target: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    data_test: Option<PyReadonlyArray2<f64>>,
    num_samples: Option<usize>,
    definition: &str,
    flow_kwargs: Option<&Bound<'py, PyDict>>,
    train_kwargs: Option<&Bound<'py, PyDict>>,
    seed: u64,
    verbose: bool,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Vec<f64>)> {
    check_columns(&data, data_test.as_ref(), &[&inputs, &target])?;
    let fc = parse_flow_cfg(flow_kwargs)?;
    let tc = parse_train_cfg(train_kwargs, verbose)?;
    let dt = data_test.as_ref().map(|d| d.as_array());
    let (ptw, avg) = neural::partial_information_spectra(
        &inputs,
        &target,
        &data.as_array(),
        dt.as_ref(),
        num_samples,
        definition,
        &fc,
        &tc,
        seed,
    )
    .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn differential_entropy_rate<'py>(
    py: Python<'py>,
    idxs: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    lag: usize,
    data_test: Option<PyReadonlyArray2<f64>>,
    flow_kwargs: Option<&Bound<'py, PyDict>>,
    train_kwargs: Option<&Bound<'py, PyDict>>,
    verbose: bool,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64, PyNormalizingFlow)> {
    check_columns(&data, data_test.as_ref(), &[&idxs])?;
    let fc = parse_flow_cfg(flow_kwargs)?;
    let tc = parse_train_cfg(train_kwargs, verbose)?;
    let dt = data_test.as_ref().map(|d| d.as_array());
    let (ptw, avg, flow) =
        neural::differential_entropy_rate(&idxs, &data.as_array(), lag, dt.as_ref(), &fc, &tc)
            .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg, PyNormalizingFlow { inner: flow }))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn mutual_information_rate<'py>(
    py: Python<'py>,
    idxs_x: Vec<usize>,
    idxs_y: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    lag: usize,
    data_test: Option<PyReadonlyArray2<f64>>,
    flow_kwargs: Option<&Bound<'py, PyDict>>,
    train_kwargs: Option<&Bound<'py, PyDict>>,
    verbose: bool,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    check_columns_opt(&data, data_test.as_ref(), &[&idxs_x, &idxs_y], false)?;
    let fc = parse_flow_cfg(flow_kwargs)?;
    let tc = parse_train_cfg(train_kwargs, verbose)?;
    let dt = data_test.as_ref().map(|d| d.as_array());
    let (ptw, avg) = neural::mutual_information_rate(
        &idxs_x,
        &idxs_y,
        &data.as_array(),
        lag,
        dt.as_ref(),
        &fc,
        &tc,
    )
    .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn total_correlation_rate<'py>(
    py: Python<'py>,
    idxs: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    lag: usize,
    data_test: Option<PyReadonlyArray2<f64>>,
    flow_kwargs: Option<&Bound<'py, PyDict>>,
    train_kwargs: Option<&Bound<'py, PyDict>>,
    verbose: bool,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    check_columns(&data, data_test.as_ref(), &[&idxs])?;
    let fc = parse_flow_cfg(flow_kwargs)?;
    let tc = parse_train_cfg(train_kwargs, verbose)?;
    let dt = data_test.as_ref().map(|d| d.as_array());
    let (ptw, avg) =
        neural::total_correlation_rate(&idxs, &data.as_array(), lag, dt.as_ref(), &fc, &tc)
            .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn dual_total_correlation_rate<'py>(
    py: Python<'py>,
    idxs: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    lag: usize,
    data_test: Option<PyReadonlyArray2<f64>>,
    flow_kwargs: Option<&Bound<'py, PyDict>>,
    train_kwargs: Option<&Bound<'py, PyDict>>,
    verbose: bool,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    check_columns(&data, data_test.as_ref(), &[&idxs])?;
    let fc = parse_flow_cfg(flow_kwargs)?;
    let tc = parse_train_cfg(train_kwargs, verbose)?;
    let dt = data_test.as_ref().map(|d| d.as_array());
    let (ptw, avg) =
        neural::dual_total_correlation_rate(&idxs, &data.as_array(), lag, dt.as_ref(), &fc, &tc)
            .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn s_information_rate<'py>(
    py: Python<'py>,
    idxs: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    lag: usize,
    data_test: Option<PyReadonlyArray2<f64>>,
    flow_kwargs: Option<&Bound<'py, PyDict>>,
    train_kwargs: Option<&Bound<'py, PyDict>>,
    verbose: bool,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    check_columns(&data, data_test.as_ref(), &[&idxs])?;
    let fc = parse_flow_cfg(flow_kwargs)?;
    let tc = parse_train_cfg(train_kwargs, verbose)?;
    let dt = data_test.as_ref().map(|d| d.as_array());
    let (ptw, avg) =
        neural::s_information_rate(&idxs, &data.as_array(), lag, dt.as_ref(), &fc, &tc)
            .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn o_information_rate<'py>(
    py: Python<'py>,
    idxs: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    lag: usize,
    data_test: Option<PyReadonlyArray2<f64>>,
    flow_kwargs: Option<&Bound<'py, PyDict>>,
    train_kwargs: Option<&Bound<'py, PyDict>>,
    verbose: bool,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    check_columns(&data, data_test.as_ref(), &[&idxs])?;
    let fc = parse_flow_cfg(flow_kwargs)?;
    let tc = parse_train_cfg(train_kwargs, verbose)?;
    let dt = data_test.as_ref().map(|d| d.as_array());
    let (ptw, avg) =
        neural::o_information_rate(&idxs, &data.as_array(), lag, dt.as_ref(), &fc, &tc)
            .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyNormalizingFlow>()?;
    m.add_function(wrap_pyfunction!(differential_entropy, m)?)?;
    m.add_function(wrap_pyfunction!(conditional_entropy, m)?)?;
    m.add_function(wrap_pyfunction!(mutual_information, m)?)?;
    m.add_function(wrap_pyfunction!(conditional_mutual_information, m)?)?;
    m.add_function(wrap_pyfunction!(kullback_leibler_divergence, m)?)?;
    m.add_function(wrap_pyfunction!(total_correlation, m)?)?;
    m.add_function(wrap_pyfunction!(higher_order_information, m)?)?;
    m.add_function(wrap_pyfunction!(dual_total_correlation, m)?)?;
    m.add_function(wrap_pyfunction!(s_information, m)?)?;
    m.add_function(wrap_pyfunction!(o_information, m)?)?;
    m.add_function(wrap_pyfunction!(description_complexity, m)?)?;
    m.add_function(wrap_pyfunction!(co_information, m)?)?;
    m.add_function(wrap_pyfunction!(tse_complexity, m)?)?;
    m.add_function(wrap_pyfunction!(connected_information, m)?)?;
    m.add_function(wrap_pyfunction!(partial_entropy_decomposition, m)?)?;
    m.add_function(wrap_pyfunction!(partial_information_decomposition, m)?)?;
    m.add_function(wrap_pyfunction!(integrated_information_decomposition, m)?)?;
    m.add_function(wrap_pyfunction!(generalized_information_decomposition, m)?)?;
    m.add_function(wrap_pyfunction!(idep_partial_information_decomposition, m)?)?;
    m.add_function(wrap_pyfunction!(alpha_synergistic_entropy, m)?)?;
    m.add_function(wrap_pyfunction!(partial_entropy_spectra, m)?)?;
    m.add_function(wrap_pyfunction!(partial_kullback_leibler_spectra, m)?)?;
    m.add_function(wrap_pyfunction!(partial_total_correlation_spectra, m)?)?;
    m.add_function(wrap_pyfunction!(partial_information_spectra, m)?)?;
    m.add_function(wrap_pyfunction!(differential_entropy_rate, m)?)?;
    m.add_function(wrap_pyfunction!(mutual_information_rate, m)?)?;
    m.add_function(wrap_pyfunction!(total_correlation_rate, m)?)?;
    m.add_function(wrap_pyfunction!(dual_total_correlation_rate, m)?)?;
    m.add_function(wrap_pyfunction!(s_information_rate, m)?)?;
    m.add_function(wrap_pyfunction!(o_information_rate, m)?)?;
    Ok(())
}
