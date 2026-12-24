use crate::gaussian::{ContinuousPhiIdOutput, ContinuousPidOutput};
use crate::mixed;
use crate::pybindings::{atom_to_py, err_to_py, idep_to_py, product_atom_to_py};
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2, ToPyArray};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

#[pyfunction]
fn shannon_entropy<'py>(
    py: Python<'py>,
    discrete_vars: PyReadonlyArray2<i64>,
    continuous_vars: PyReadonlyArray2<f64>,
    continuous_estimator: &str,
    k: usize,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    let (ptw, avg) = mixed::shannon_entropy(
        &discrete_vars.as_array(),
        &continuous_vars.as_array(),
        continuous_estimator,
        k,
    )
    .map_err(err_to_py)?;
    Ok((ptw.into_pyarray(py), avg))
}

#[pyfunction]
fn conditional_entropy<'py>(
    py: Python<'py>,
    discrete_vars: PyReadonlyArray2<i64>,
    continuous_vars: PyReadonlyArray2<f64>,
    conditional: &str,
    continuous_estimator: &str,
    k: usize,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    let (ptw, avg) = mixed::conditional_entropy(
        &discrete_vars.as_array(),
        &continuous_vars.as_array(),
        conditional,
        continuous_estimator,
        k,
    )
    .map_err(err_to_py)?;
    Ok((ptw.into_pyarray(py), avg))
}

#[pyfunction]
fn mutual_information<'py>(
    py: Python<'py>,
    discrete_vars: PyReadonlyArray2<i64>,
    continuous_vars: PyReadonlyArray2<f64>,
    continuous_estimator: &str,
    k: usize,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    let (ptw, avg) = mixed::mutual_information(
        &discrete_vars.as_array(),
        &continuous_vars.as_array(),
        continuous_estimator,
        k,
    )
    .map_err(err_to_py)?;
    Ok((ptw.into_pyarray(py), avg))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn conditional_mutual_information<'py>(
    py: Python<'py>,
    idxs_x: Vec<usize>,
    idxs_y: Vec<usize>,
    idxs_z: Vec<usize>,
    discrete_vars: PyReadonlyArray2<i64>,
    continuous_vars: PyReadonlyArray2<f64>,
    continuous_estimator: &str,
    k: usize,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    let (ptw, avg) = mixed::conditional_mutual_information(
        &idxs_x,
        &idxs_y,
        &idxs_z,
        &discrete_vars.as_array(),
        &continuous_vars.as_array(),
        continuous_estimator,
        k,
    )
    .map_err(err_to_py)?;
    Ok((ptw.into_pyarray(py), avg))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn kullback_leibler_divergence<'py>(
    py: Python<'py>,
    discrete_posterior: PyReadonlyArray2<i64>,
    continuous_posterior: PyReadonlyArray2<f64>,
    discrete_prior: PyReadonlyArray2<i64>,
    continuous_prior: PyReadonlyArray2<f64>,
    continuous_estimator: &str,
    k: usize,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    let (ptw, avg) = mixed::kullback_leibler_divergence(
        &discrete_posterior.as_array(),
        &continuous_posterior.as_array(),
        &discrete_prior.as_array(),
        &continuous_prior.as_array(),
        continuous_estimator,
        k,
    )
    .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
fn total_correlation<'py>(
    py: Python<'py>,
    discrete_vars: PyReadonlyArray2<i64>,
    continuous_vars: PyReadonlyArray2<f64>,
    idxs: Option<Vec<usize>>,
    continuous_estimator: &str,
    k: usize,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    let (ptw, avg) = mixed::total_correlation(
        &discrete_vars.as_array(),
        &continuous_vars.as_array(),
        idxs.as_deref(),
        continuous_estimator,
        k,
    )
    .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
fn dual_total_correlation<'py>(
    py: Python<'py>,
    discrete_vars: PyReadonlyArray2<i64>,
    continuous_vars: PyReadonlyArray2<f64>,
    idxs: Option<Vec<usize>>,
    continuous_estimator: &str,
    k: usize,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    let (ptw, avg) = mixed::dual_total_correlation(
        &discrete_vars.as_array(),
        &continuous_vars.as_array(),
        idxs.as_deref(),
        continuous_estimator,
        k,
    )
    .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
fn s_information<'py>(
    py: Python<'py>,
    discrete_vars: PyReadonlyArray2<i64>,
    continuous_vars: PyReadonlyArray2<f64>,
    idxs: Option<Vec<usize>>,
    continuous_estimator: &str,
    k: usize,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    let (ptw, avg) = mixed::s_information(
        &discrete_vars.as_array(),
        &continuous_vars.as_array(),
        idxs.as_deref(),
        continuous_estimator,
        k,
    )
    .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
fn o_information<'py>(
    py: Python<'py>,
    discrete_vars: PyReadonlyArray2<i64>,
    continuous_vars: PyReadonlyArray2<f64>,
    idxs: Option<Vec<usize>>,
    continuous_estimator: &str,
    k: usize,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    let (ptw, avg) = mixed::o_information(
        &discrete_vars.as_array(),
        &continuous_vars.as_array(),
        idxs.as_deref(),
        continuous_estimator,
        k,
    )
    .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
fn description_complexity<'py>(
    py: Python<'py>,
    discrete_vars: PyReadonlyArray2<i64>,
    continuous_vars: PyReadonlyArray2<f64>,
    idxs: Option<Vec<usize>>,
    continuous_estimator: &str,
    k: usize,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    let (ptw, avg) = mixed::description_complexity(
        &discrete_vars.as_array(),
        &continuous_vars.as_array(),
        idxs.as_deref(),
        continuous_estimator,
        k,
    )
    .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
fn co_information<'py>(
    py: Python<'py>,
    discrete_vars: PyReadonlyArray2<i64>,
    continuous_vars: PyReadonlyArray2<f64>,
    idxs: Option<Vec<usize>>,
    continuous_estimator: &str,
    k: usize,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    let (ptw, avg) = mixed::co_information(
        &discrete_vars.as_array(),
        &continuous_vars.as_array(),
        idxs.as_deref(),
        continuous_estimator,
        k,
    )
    .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn tse_complexity(
    discrete_vars: PyReadonlyArray2<i64>,
    continuous_vars: PyReadonlyArray2<f64>,
    num_samples: usize,
    idxs: Option<Vec<usize>>,
    continuous_estimator: &str,
    k: usize,
    seed: u64,
) -> PyResult<f64> {
    mixed::tse_complexity(
        &discrete_vars.as_array(),
        &continuous_vars.as_array(),
        num_samples,
        idxs.as_deref(),
        continuous_estimator,
        k,
        seed,
    )
    .map_err(err_to_py)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn connected_information(
    discrete_vars: PyReadonlyArray2<i64>,
    continuous_vars: PyReadonlyArray2<f64>,
    idxs: Option<Vec<usize>>,
    maximum_order: Option<usize>,
    continuous_estimator: &str,
    k: usize,
    n_bins: Option<usize>,
) -> PyResult<Vec<f64>> {
    mixed::connected_information(
        &discrete_vars.as_array(),
        &continuous_vars.as_array(),
        idxs.as_deref(),
        maximum_order,
        continuous_estimator,
        k,
        n_bins,
    )
    .map_err(err_to_py)
}

#[pyfunction]
fn partial_entropy_decomposition<'py>(
    py: Python<'py>,
    discrete_vars: PyReadonlyArray2<i64>,
    continuous_vars: PyReadonlyArray2<f64>,
    inputs: Option<Vec<usize>>,
    continuous_estimator: &str,
    k: usize,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    let (ptw, avg) = mixed::partial_entropy_decomposition(
        &discrete_vars.as_array(),
        &continuous_vars.as_array(),
        inputs.as_deref(),
        continuous_estimator,
        k,
    )
    .map_err(err_to_py)?;
    let ptw_py = PyDict::new(py);
    let avg_py = PyDict::new(py);
    for ((a, arr), (_, v)) in ptw.into_iter().zip(avg) {
        let key = atom_to_py(py, &a)?;
        ptw_py.set_item(&key, arr.into_pyarray(py))?;
        avg_py.set_item(&key, v)?;
    }
    Ok((ptw_py, avg_py))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn partial_information_decomposition<'py>(
    py: Python<'py>,
    inputs: Vec<usize>,
    target: Vec<usize>,
    discrete_vars: PyReadonlyArray2<i64>,
    continuous_vars: PyReadonlyArray2<f64>,
    redundancy_function: &str,
    continuous_estimator: &str,
    k: usize,
) -> PyResult<Py<PyAny>> {
    let out = mixed::partial_information_decomposition(
        &inputs,
        &target,
        &discrete_vars.as_array(),
        &continuous_vars.as_array(),
        redundancy_function,
        continuous_estimator,
        k,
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
            let avg_py = PyDict::new(py);
            for ((a, arr), (_, v)) in ptw.into_iter().zip(avg) {
                let key = atom_to_py(py, &a)?;
                ptw_py.set_item(&key, arr.into_pyarray(py))?;
                avg_py.set_item(&key, v)?;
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
    discrete_vars: PyReadonlyArray2<i64>,
    continuous_vars: PyReadonlyArray2<f64>,
    redundancy_function: &str,
    continuous_estimator: &str,
    k: usize,
) -> PyResult<Py<PyAny>> {
    let out = mixed::integrated_information_decomposition(
        &inputs,
        &target,
        &discrete_vars.as_array(),
        &continuous_vars.as_array(),
        redundancy_function,
        continuous_estimator,
        k,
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
            let avg_py = PyDict::new(py);
            for ((a, arr), (_, v)) in ptw.into_iter().zip(avg) {
                let key = product_atom_to_py(py, &a)?;
                ptw_py.set_item(&key, arr.into_pyarray(py))?;
                avg_py.set_item(&key, v)?;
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
    inputs: Option<Vec<usize>>,
    discrete_posterior: PyReadonlyArray2<i64>,
    continuous_posterior: PyReadonlyArray2<f64>,
    discrete_prior: PyReadonlyArray2<i64>,
    continuous_prior: PyReadonlyArray2<f64>,
    continuous_estimator: &str,
    k: usize,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    let (ptw, avg) = mixed::generalized_information_decomposition(
        inputs.as_deref(),
        &discrete_posterior.as_array(),
        &continuous_posterior.as_array(),
        &discrete_prior.as_array(),
        &continuous_prior.as_array(),
        continuous_estimator,
        k,
    )
    .map_err(err_to_py)?;
    let ptw_py = PyDict::new(py);
    let avg_py = PyDict::new(py);
    for ((a, arr), (_, v)) in ptw.into_iter().zip(avg) {
        let key = atom_to_py(py, &a)?;
        ptw_py.set_item(&key, arr.into_pyarray(py))?;
        avg_py.set_item(&key, v)?;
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
    discrete_vars: PyReadonlyArray2<i64>,
    continuous_vars: PyReadonlyArray2<f64>,
    continuous_estimator: &str,
    k: usize,
    n_bins: Option<usize>,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let res = mixed::idep_partial_information_decomposition(
        &input_0,
        &input_1,
        &target,
        &discrete_vars.as_array(),
        &continuous_vars.as_array(),
        continuous_estimator,
        k,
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
    discrete_vars: PyReadonlyArray2<i64>,
    continuous_vars: PyReadonlyArray2<f64>,
    idxs: Option<Vec<usize>>,
    alpha: usize,
    num_samples: Option<usize>,
    definition: &str,
    continuous_estimator: &str,
    k: usize,
    seed: u64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    let (ptw, avg) = mixed::alpha_synergistic_entropy(
        &discrete_vars.as_array(),
        &continuous_vars.as_array(),
        idxs.as_deref(),
        alpha,
        num_samples,
        definition,
        continuous_estimator,
        k,
        seed,
    )
    .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn partial_entropy_spectra<'py>(
    py: Python<'py>,
    discrete_vars: PyReadonlyArray2<i64>,
    continuous_vars: PyReadonlyArray2<f64>,
    idxs: Option<Vec<usize>>,
    num_samples: Option<usize>,
    definition: &str,
    continuous_estimator: &str,
    k: usize,
    seed: u64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Vec<f64>)> {
    let (ptw, avg) = mixed::partial_entropy_spectra(
        &discrete_vars.as_array(),
        &continuous_vars.as_array(),
        idxs.as_deref(),
        num_samples,
        definition,
        continuous_estimator,
        k,
        seed,
    )
    .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn partial_kullback_leibler_spectra<'py>(
    py: Python<'py>,
    discrete_posterior: PyReadonlyArray2<i64>,
    continuous_posterior: PyReadonlyArray2<f64>,
    discrete_prior: PyReadonlyArray2<i64>,
    continuous_prior: PyReadonlyArray2<f64>,
    idxs: Option<Vec<usize>>,
    num_samples: Option<usize>,
    definition: &str,
    continuous_estimator: &str,
    k: usize,
    seed: u64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Vec<f64>)> {
    let (ptw, avg) = mixed::partial_kullback_leibler_spectra(
        &discrete_posterior.as_array(),
        &continuous_posterior.as_array(),
        &discrete_prior.as_array(),
        &continuous_prior.as_array(),
        idxs.as_deref(),
        num_samples,
        definition,
        continuous_estimator,
        k,
        seed,
    )
    .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn partial_total_correlation_spectra<'py>(
    py: Python<'py>,
    discrete_vars: PyReadonlyArray2<i64>,
    continuous_vars: PyReadonlyArray2<f64>,
    idxs: Option<Vec<usize>>,
    num_samples: Option<usize>,
    definition: &str,
    continuous_estimator: &str,
    k: usize,
    seed: u64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Vec<f64>)> {
    let (ptw, avg) = mixed::partial_total_correlation_spectra(
        &discrete_vars.as_array(),
        &continuous_vars.as_array(),
        idxs.as_deref(),
        num_samples,
        definition,
        continuous_estimator,
        k,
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
    discrete_vars: PyReadonlyArray2<i64>,
    continuous_vars: PyReadonlyArray2<f64>,
    num_samples: Option<usize>,
    definition: &str,
    continuous_estimator: &str,
    k: usize,
    seed: u64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Vec<f64>)> {
    let (ptw, avg) = mixed::partial_information_spectra(
        &inputs,
        &target,
        &discrete_vars.as_array(),
        &continuous_vars.as_array(),
        num_samples,
        definition,
        continuous_estimator,
        k,
        seed,
    )
    .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
fn shannon_entropy_rate<'py>(
    py: Python<'py>,
    idxs: Option<Vec<usize>>,
    discrete_vars: PyReadonlyArray2<i64>,
    continuous_vars: PyReadonlyArray2<f64>,
    lag: usize,
    continuous_estimator: &str,
    k: usize,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    let (ptw, avg) = mixed::shannon_entropy_rate(
        idxs.as_deref(),
        &discrete_vars.as_array(),
        &continuous_vars.as_array(),
        lag,
        continuous_estimator,
        k,
    )
    .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn mutual_information_rate<'py>(
    py: Python<'py>,
    idxs_x: Vec<usize>,
    idxs_y: Vec<usize>,
    discrete_vars: PyReadonlyArray2<i64>,
    continuous_vars: PyReadonlyArray2<f64>,
    lag: usize,
    continuous_estimator: &str,
    k: usize,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    let (ptw, avg) = mixed::mutual_information_rate(
        &idxs_x,
        &idxs_y,
        &discrete_vars.as_array(),
        &continuous_vars.as_array(),
        lag,
        continuous_estimator,
        k,
    )
    .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
fn total_correlation_rate<'py>(
    py: Python<'py>,
    idxs: Option<Vec<usize>>,
    discrete_vars: PyReadonlyArray2<i64>,
    continuous_vars: PyReadonlyArray2<f64>,
    lag: usize,
    continuous_estimator: &str,
    k: usize,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    let (ptw, avg) = mixed::total_correlation_rate(
        idxs.as_deref(),
        &discrete_vars.as_array(),
        &continuous_vars.as_array(),
        lag,
        continuous_estimator,
        k,
    )
    .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
fn dual_total_correlation_rate<'py>(
    py: Python<'py>,
    idxs: Option<Vec<usize>>,
    discrete_vars: PyReadonlyArray2<i64>,
    continuous_vars: PyReadonlyArray2<f64>,
    lag: usize,
    continuous_estimator: &str,
    k: usize,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    let (ptw, avg) = mixed::dual_total_correlation_rate(
        idxs.as_deref(),
        &discrete_vars.as_array(),
        &continuous_vars.as_array(),
        lag,
        continuous_estimator,
        k,
    )
    .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
fn s_information_rate<'py>(
    py: Python<'py>,
    idxs: Option<Vec<usize>>,
    discrete_vars: PyReadonlyArray2<i64>,
    continuous_vars: PyReadonlyArray2<f64>,
    lag: usize,
    continuous_estimator: &str,
    k: usize,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    let (ptw, avg) = mixed::s_information_rate(
        idxs.as_deref(),
        &discrete_vars.as_array(),
        &continuous_vars.as_array(),
        lag,
        continuous_estimator,
        k,
    )
    .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
fn o_information_rate<'py>(
    py: Python<'py>,
    idxs: Option<Vec<usize>>,
    discrete_vars: PyReadonlyArray2<i64>,
    continuous_vars: PyReadonlyArray2<f64>,
    lag: usize,
    continuous_estimator: &str,
    k: usize,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    let (ptw, avg) = mixed::o_information_rate(
        idxs.as_deref(),
        &discrete_vars.as_array(),
        &continuous_vars.as_array(),
        lag,
        continuous_estimator,
        k,
    )
    .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(shannon_entropy, m)?)?;
    m.add_function(wrap_pyfunction!(conditional_entropy, m)?)?;
    m.add_function(wrap_pyfunction!(mutual_information, m)?)?;
    m.add_function(wrap_pyfunction!(conditional_mutual_information, m)?)?;
    m.add_function(wrap_pyfunction!(kullback_leibler_divergence, m)?)?;
    m.add_function(wrap_pyfunction!(total_correlation, m)?)?;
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
    m.add_function(wrap_pyfunction!(shannon_entropy_rate, m)?)?;
    m.add_function(wrap_pyfunction!(mutual_information_rate, m)?)?;
    m.add_function(wrap_pyfunction!(total_correlation_rate, m)?)?;
    m.add_function(wrap_pyfunction!(dual_total_correlation_rate, m)?)?;
    m.add_function(wrap_pyfunction!(s_information_rate, m)?)?;
    m.add_function(wrap_pyfunction!(o_information_rate, m)?)?;
    Ok(())
}
