use crate::gaussian::{self, ContinuousPhiIdOutput, ContinuousPidOutput};
use crate::pybindings::{atom_to_py, err_to_py, idep_to_py, product_atom_to_py};
use num_complex::Complex64;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, ToPyArray};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

#[pyfunction]
fn estimate_covariance<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let c = gaussian::resolve_cov(None, &data.as_array()).map_err(err_to_py)?;
    Ok(c.to_pyarray(py))
}

#[pyfunction]
fn covariance_to_correlation<'py>(
    py: Python<'py>,
    cov: PyReadonlyArray2<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let a = cov.as_array();
    if a.nrows() != a.ncols() {
        return Err(err_to_py("Matrix must be square.".into()));
    }
    Ok(gaussian::covariance_to_correlation(&a).to_pyarray(py))
}

#[pyfunction]
fn correlation_to_mutual_information<'py>(
    py: Python<'py>,
    cov: PyReadonlyArray2<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let a = cov.as_array();
    if a.nrows() != a.ncols() {
        return Err(err_to_py("Matrix must be square.".into()));
    }
    Ok(gaussian::correlation_to_mutual_information(&a).to_pyarray(py))
}

#[pyfunction]
fn copula_transform<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<f64>,
) -> (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>) {
    let (z, r) = gaussian::copula_transform(&x.as_array());
    (z.to_pyarray(py), r.to_pyarray(py))
}

#[pyfunction]
fn differential_entropy(cov: PyReadonlyArray2<f64>, idxs: Option<Vec<usize>>) -> f64 {
    gaussian::differential_entropy(&cov.as_array(), idxs.as_deref())
}

#[pyfunction]
fn local_differential_entropy<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    cov: Option<PyReadonlyArray2<f64>>,
    idxs: Option<Vec<usize>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let c_view = cov.as_ref().map(|c| c.as_array());
    let arr = gaussian::local_differential_entropy(&data.as_array(), c_view.as_ref(), idxs.as_deref())
        .map_err(err_to_py)?;
    Ok(arr.to_pyarray(py))
}

#[pyfunction]
fn local_differential_entropy_1d<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let x = data.as_array();
    if x.is_empty() || x.iter().any(|v| !v.is_finite()) {
        return Err(err_to_py(
            "Expected a nonempty finite Gaussian sample".into(),
        ));
    }
    Ok(gaussian::local_differential_entropy_1d(&x).to_pyarray(py))
}

#[pyfunction]
fn conditional_entropy(
    idxs_x: Vec<usize>,
    idxs_y: Vec<usize>,
    cov: PyReadonlyArray2<f64>,
) -> f64 {
    gaussian::conditional_entropy(&idxs_x, &idxs_y, &cov.as_array())
}

#[pyfunction]
fn local_conditional_entropy<'py>(
    py: Python<'py>,
    idxs_x: Vec<usize>,
    idxs_y: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    cov: Option<PyReadonlyArray2<f64>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let c_view = cov.as_ref().map(|c| c.as_array());
    let arr = gaussian::local_conditional_entropy(&idxs_x, &idxs_y, &data.as_array(), c_view.as_ref())
        .map_err(err_to_py)?;
    Ok(arr.to_pyarray(py))
}

#[pyfunction]
fn mutual_information(
    idxs_x: Vec<usize>,
    idxs_y: Vec<usize>,
    cov: PyReadonlyArray2<f64>,
) -> f64 {
    gaussian::mutual_information(&idxs_x, &idxs_y, &cov.as_array())
}

#[pyfunction]
fn local_mutual_information<'py>(
    py: Python<'py>,
    idxs_x: Vec<usize>,
    idxs_y: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    cov: Option<PyReadonlyArray2<f64>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let c_view = cov.as_ref().map(|c| c.as_array());
    let arr = gaussian::local_mutual_information(&idxs_x, &idxs_y, &data.as_array(), c_view.as_ref())
        .map_err(err_to_py)?;
    Ok(arr.to_pyarray(py))
}

#[pyfunction]
fn conditional_mutual_information(
    idxs_x: Vec<usize>,
    idxs_y: Vec<usize>,
    idxs_z: Vec<usize>,
    cov: PyReadonlyArray2<f64>,
) -> f64 {
    gaussian::conditional_mutual_information(&idxs_x, &idxs_y, &idxs_z, &cov.as_array())
}

#[pyfunction]
fn local_conditional_mutual_information<'py>(
    py: Python<'py>,
    idxs_x: Vec<usize>,
    idxs_y: Vec<usize>,
    idxs_z: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    cov: Option<PyReadonlyArray2<f64>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let c_view = cov.as_ref().map(|c| c.as_array());
    let arr = gaussian::local_conditional_mutual_information(
        &idxs_x,
        &idxs_y,
        &idxs_z,
        &data.as_array(),
        c_view.as_ref(),
    )
    .map_err(err_to_py)?;
    Ok(arr.to_pyarray(py))
}

#[pyfunction]
fn kullback_leibler_divergence(
    cov_posterior: PyReadonlyArray2<f64>,
    cov_prior: PyReadonlyArray2<f64>,
    mu_posterior: Option<PyReadonlyArray1<f64>>,
    mu_prior: Option<PyReadonlyArray1<f64>>,
) -> PyResult<f64> {
    let mp = mu_posterior.as_ref().map(|a| a.as_array());
    let mq = mu_prior.as_ref().map(|a| a.as_array());
    gaussian::kullback_leibler_divergence(
        &cov_posterior.as_array(),
        &cov_prior.as_array(),
        mp.as_ref(),
        mq.as_ref(),
    )
    .map_err(err_to_py)
}

#[pyfunction]
fn local_kullback_leibler_divergence<'py>(
    py: Python<'py>,
    cov_posterior: PyReadonlyArray2<f64>,
    cov_prior: PyReadonlyArray2<f64>,
    data: PyReadonlyArray2<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let arr = gaussian::local_kullback_leibler_divergence(
        &cov_posterior.as_array(),
        &cov_prior.as_array(),
        &data.as_array(),
    )
    .map_err(err_to_py)?;
    Ok(arr.to_pyarray(py))
}

#[pyfunction]
fn total_correlation(cov: PyReadonlyArray2<f64>, idxs: Option<Vec<usize>>) -> f64 {
    gaussian::total_correlation(&cov.as_array(), idxs.as_deref())
}

#[pyfunction]
fn local_total_correlation<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    cov: Option<PyReadonlyArray2<f64>>,
    idxs: Option<Vec<usize>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let c_view = cov.as_ref().map(|c| c.as_array());
    let arr = gaussian::local_total_correlation(&data.as_array(), c_view.as_ref(), idxs.as_deref())
        .map_err(err_to_py)?;
    Ok(arr.to_pyarray(py))
}

#[pyfunction]
fn delta_k(k: i64, cov: PyReadonlyArray2<f64>, idxs: Option<Vec<usize>>) -> f64 {
    gaussian::delta_k(k, &cov.as_array(), idxs.as_deref())
}

#[pyfunction]
fn local_delta_k<'py>(
    py: Python<'py>,
    k: i64,
    data: PyReadonlyArray2<f64>,
    cov: Option<PyReadonlyArray2<f64>>,
    idxs: Option<Vec<usize>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let c_view = cov.as_ref().map(|c| c.as_array());
    let arr = gaussian::local_delta_k(k, &data.as_array(), c_view.as_ref(), idxs.as_deref())
        .map_err(err_to_py)?;
    Ok(arr.to_pyarray(py))
}

#[pyfunction]
fn s_information(cov: PyReadonlyArray2<f64>, idxs: Option<Vec<usize>>) -> f64 {
    gaussian::s_information(&cov.as_array(), idxs.as_deref())
}

#[pyfunction]
fn local_s_information<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    cov: Option<PyReadonlyArray2<f64>>,
    idxs: Option<Vec<usize>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let c_view = cov.as_ref().map(|c| c.as_array());
    let arr = gaussian::local_s_information(&data.as_array(), c_view.as_ref(), idxs.as_deref())
        .map_err(err_to_py)?;
    Ok(arr.to_pyarray(py))
}

#[pyfunction]
fn dual_total_correlation(cov: PyReadonlyArray2<f64>, idxs: Option<Vec<usize>>) -> f64 {
    gaussian::dual_total_correlation(&cov.as_array(), idxs.as_deref())
}

#[pyfunction]
fn local_dual_total_correlation<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    cov: Option<PyReadonlyArray2<f64>>,
    idxs: Option<Vec<usize>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let c_view = cov.as_ref().map(|c| c.as_array());
    let arr =
        gaussian::local_dual_total_correlation(&data.as_array(), c_view.as_ref(), idxs.as_deref())
            .map_err(err_to_py)?;
    Ok(arr.to_pyarray(py))
}

#[pyfunction]
fn o_information(cov: PyReadonlyArray2<f64>, idxs: Option<Vec<usize>>) -> f64 {
    gaussian::o_information(&cov.as_array(), idxs.as_deref())
}

#[pyfunction]
fn local_o_information<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    cov: Option<PyReadonlyArray2<f64>>,
    idxs: Option<Vec<usize>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let c_view = cov.as_ref().map(|c| c.as_array());
    let arr = gaussian::local_o_information(&data.as_array(), c_view.as_ref(), idxs.as_deref())
        .map_err(err_to_py)?;
    Ok(arr.to_pyarray(py))
}

#[pyfunction]
fn description_complexity(cov: PyReadonlyArray2<f64>, idxs: Option<Vec<usize>>) -> f64 {
    gaussian::description_complexity(&cov.as_array(), idxs.as_deref())
}

#[pyfunction]
fn local_description_complexity<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    cov: Option<PyReadonlyArray2<f64>>,
    idxs: Option<Vec<usize>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let c_view = cov.as_ref().map(|c| c.as_array());
    let arr =
        gaussian::local_description_complexity(&data.as_array(), c_view.as_ref(), idxs.as_deref())
            .map_err(err_to_py)?;
    Ok(arr.to_pyarray(py))
}

#[pyfunction]
fn co_information(cov: PyReadonlyArray2<f64>, idxs: Option<Vec<usize>>) -> PyResult<f64> {
    crate::core_math::check_subset_size(
        idxs.as_ref().map_or(cov.as_array().nrows(), Vec::len),
        None,
    )
    .map_err(err_to_py)?;
    Ok(gaussian::co_information(&cov.as_array(), idxs.as_deref()))
}

#[pyfunction]
fn local_co_information<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    cov: Option<PyReadonlyArray2<f64>>,
    idxs: Option<Vec<usize>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let c_view = cov.as_ref().map(|c| c.as_array());
    let arr = gaussian::local_co_information(&data.as_array(), c_view.as_ref(), idxs.as_deref())
        .map_err(err_to_py)?;
    Ok(arr.to_pyarray(py))
}

#[pyfunction]
fn tse_complexity(num_samples: usize, cov: PyReadonlyArray2<f64>, seed: u64) -> f64 {
    gaussian::tse_complexity(num_samples, &cov.as_array(), seed)
}

#[pyfunction]
fn constrained_maximum_entropy_covariance<'py>(
    py: Python<'py>,
    cov: PyReadonlyArray2<f64>,
    marginal_constraints: Option<Vec<Vec<usize>>>,
    order: Option<usize>,
    max_iters: usize,
    tol: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let res = gaussian::constrained_maximum_entropy_covariance(
        &cov.as_array(),
        marginal_constraints.as_deref(),
        order,
        max_iters,
        tol,
    )
    .map_err(err_to_py)?;
    Ok(res.to_pyarray(py))
}

#[pyfunction]
fn connected_information(
    cov: PyReadonlyArray2<f64>,
    idxs: Option<Vec<usize>>,
    maximum_order: Option<usize>,
) -> PyResult<Vec<f64>> {
    gaussian::connected_information(&cov.as_array(), idxs.as_deref(), maximum_order)
        .map_err(err_to_py)
}

#[pyfunction]
fn _extended_sources<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    columns: Vec<usize>,
    cov: Option<PyReadonlyArray2<f64>>,
) -> PyResult<(usize, Bound<'py, PyDict>)> {
    let c = cov.as_ref().map(|c| c.as_array());
    let (bits, map) =
        gaussian::extended_sources(&data.as_array(), c.as_ref(), &columns).map_err(err_to_py)?;
    let out = PyDict::new(py);
    for (key, row) in map {
        let values: Vec<_> = row.iter().map(|v| v.to_signed_bytes_le()).collect();
        out.set_item(PyTuple::new(py, key)?, values)?;
    }
    Ok((bits, out))
}

#[pyfunction]
fn local_precompute_sources<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    cov: Option<PyReadonlyArray2<f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let c_view = cov.as_ref().map(|c| c.as_array());
    let map = gaussian::local_precompute_sources(&data.as_array(), c_view.as_ref())
        .map_err(err_to_py)?;
    let out = PyDict::new(py);
    for (k, v) in map {
        out.set_item(PyTuple::new(py, k.iter().copied())?, v.into_pyarray(py))?;
    }
    Ok(out)
}

#[pyfunction]
fn partial_entropy_decomposition<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    inputs: Option<Vec<usize>>,
    cov: Option<PyReadonlyArray2<f64>>,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    let c_view = cov.as_ref().map(|c| c.as_array());
    let (ptw, avg) =
        gaussian::partial_entropy_decomposition(&data.as_array(), inputs.as_deref(), c_view.as_ref())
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
fn partial_information_decomposition<'py>(
    py: Python<'py>,
    inputs: Vec<usize>,
    target: Vec<usize>,
    data: Option<PyReadonlyArray2<f64>>,
    cov: Option<PyReadonlyArray2<f64>>,
    redundancy_function: &str,
) -> PyResult<Py<PyAny>> {
    let d_view = data.as_ref().map(|d| d.as_array());
    let c_view = cov.as_ref().map(|c| c.as_array());
    let out = gaussian::partial_information_decomposition(
        &inputs,
        &target,
        d_view.as_ref(),
        c_view.as_ref(),
        redundancy_function,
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
            let tup = PyTuple::new(py, [ptw_py.into_any(), avg_py.into_any()])?;
            Ok(tup.into_any().unbind())
        }
    }
}

#[pyfunction]
fn integrated_information_decomposition<'py>(
    py: Python<'py>,
    inputs: Vec<usize>,
    target: Vec<usize>,
    data: Option<PyReadonlyArray2<f64>>,
    cov: Option<PyReadonlyArray2<f64>>,
    redundancy_function: &str,
) -> PyResult<Py<PyAny>> {
    let d_view = data.as_ref().map(|d| d.as_array());
    let c_view = cov.as_ref().map(|c| c.as_array());
    let out = gaussian::integrated_information_decomposition(
        &inputs,
        &target,
        d_view.as_ref(),
        c_view.as_ref(),
        redundancy_function,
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
            let tup = PyTuple::new(py, [ptw_py.into_any(), avg_py.into_any()])?;
            Ok(tup.into_any().unbind())
        }
    }
}

#[pyfunction]
fn generalized_information_decomposition<'py>(
    py: Python<'py>,
    inputs: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    cov_posterior: PyReadonlyArray2<f64>,
    cov_prior: PyReadonlyArray2<f64>,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    let (ptw, avg) = gaussian::generalized_information_decomposition(
        &inputs,
        &data.as_array(),
        &cov_posterior.as_array(),
        &cov_prior.as_array(),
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
fn idep_partial_information_decomposition<'py>(
    py: Python<'py>,
    input_0: Vec<usize>,
    input_1: Vec<usize>,
    target: Vec<usize>,
    cov: Option<PyReadonlyArray2<f64>>,
    data: Option<PyReadonlyArray2<f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let c_view = cov.as_ref().map(|c| c.as_array());
    let d_view = data.as_ref().map(|d| d.as_array());
    let res = gaussian::idep_partial_information_decomposition(
        &input_0,
        &input_1,
        &target,
        c_view.as_ref(),
        d_view.as_ref(),
    )
    .map_err(err_to_py)?;
    idep_to_py(py, res)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn alpha_synergistic_entropy<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    cov: Option<PyReadonlyArray2<f64>>,
    idxs: Option<Vec<usize>>,
    alpha: usize,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    let c_view = cov.as_ref().map(|c| c.as_array());
    let (ptw, avg) = gaussian::alpha_synergistic_entropy(
        &data.as_array(),
        c_view.as_ref(),
        idxs.as_deref(),
        alpha,
        num_samples,
        definition,
        seed,
    )
    .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
fn partial_entropy_spectra<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    cov: Option<PyReadonlyArray2<f64>>,
    idxs: Option<Vec<usize>>,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Vec<f64>)> {
    let c_view = cov.as_ref().map(|c| c.as_array());
    let (ptw, avg) = gaussian::partial_entropy_spectra(
        &data.as_array(),
        c_view.as_ref(),
        idxs.as_deref(),
        num_samples,
        definition,
        seed,
    )
    .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn partial_kullback_leibler_spectra<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    cov_posterior: PyReadonlyArray2<f64>,
    cov_prior: PyReadonlyArray2<f64>,
    idxs: Option<Vec<usize>>,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Vec<f64>)> {
    let (ptw, avg) = gaussian::partial_kullback_leibler_spectra(
        &data.as_array(),
        &cov_posterior.as_array(),
        &cov_prior.as_array(),
        idxs.as_deref(),
        num_samples,
        definition,
        seed,
    )
    .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
fn partial_total_correlation_spectra<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    cov: Option<PyReadonlyArray2<f64>>,
    idxs: Option<Vec<usize>>,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Vec<f64>)> {
    let c_view = cov.as_ref().map(|c| c.as_array());
    let (ptw, avg) = gaussian::partial_total_correlation_spectra(
        &data.as_array(),
        c_view.as_ref(),
        idxs.as_deref(),
        num_samples,
        definition,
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
    cov: Option<PyReadonlyArray2<f64>>,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Vec<f64>)> {
    let c_view = cov.as_ref().map(|c| c.as_array());
    let (ptw, avg) = gaussian::partial_information_spectra(
        &inputs,
        &target,
        &data.as_array(),
        c_view.as_ref(),
        num_samples,
        definition,
        seed,
    )
    .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

fn check_welch(
    idxs: &[usize],
    data: &PyReadonlyArray2<f64>,
    fs: f64,
    nperseg: usize,
    require_full_rank: bool,
) -> PyResult<()> {
    let (d, n) = data.as_array().dim();
    let m = nperseg.min(n);
    if !fs.is_finite() || fs <= 0.0 || m < 2 {
        return Err(err_to_py(
            "Welch estimation needs positive fs and at least two samples per segment".into(),
        ));
    }
    if idxs.is_empty()
        || idxs
            .iter()
            .enumerate()
            .any(|(i, &v)| v >= d || idxs[..i].contains(&v))
    {
        return Err(err_to_py("Select distinct, in-range channels".into()));
    }
    if idxs
        .iter()
        .any(|&r| data.as_array().row(r).iter().any(|v| !v.is_finite()))
    {
        return Err(err_to_py(
            "Welch estimation requires finite observations".into(),
        ));
    }
    if require_full_rank && 1 + (n - m) / (m - m / 2) < idxs.len() {
        return Err(err_to_py(
            "Fewer Welch segments than channels. Reduce nperseg or use more samples".into(),
        ));
    }
    Ok(())
}

fn rate_output<'py>(
    py: Python<'py>,
    ptw: Vec<f64>,
    avg: f64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    if !avg.is_finite() {
        return Err(err_to_py(
            "Gaussian rates require finite data and full-rank spectral matrices".into(),
        ));
    }
    Ok((PyArray1::from_vec(py, ptw), avg))
}

type CsdOutput<'py> = (Bound<'py, PyArray3<Complex64>>, Bound<'py, PyArray1<f64>>);

#[pyfunction]
fn construct_csd_tensor<'py>(
    py: Python<'py>,
    idxs: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    fs: f64,
    nperseg: usize,
) -> PyResult<CsdOutput<'py>> {
    check_welch(&idxs, &data, fs, nperseg, false)?;
    let (s, omega) = gaussian::construct_csd_tensor(&idxs, &data.as_array(), fs, nperseg);
    if s.iter().any(|v| !v.is_finite()) {
        return Err(err_to_py(
            "Welch density needs finite data and representable spectral power".into(),
        ));
    }
    Ok((s.to_pyarray(py), PyArray1::from_vec(py, omega)))
}

#[pyfunction]
fn fftfreqs_hz<'py>(
    py: Python<'py>,
    nperseg: usize,
    fs: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    if nperseg == 0 || !fs.is_finite() || fs <= 0.0 {
        return Err(err_to_py(
            "Use a positive FFT length and a positive finite sampling frequency".into(),
        ));
    }
    Ok(PyArray1::from_vec(py, gaussian::fftfreqs_hz(nperseg, fs)))
}

#[pyfunction]
fn differential_entropy_rate<'py>(
    py: Python<'py>,
    idxs: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    fs: f64,
    nperseg: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    check_welch(&idxs, &data, fs, nperseg, true)?;
    let (ptw, avg) = gaussian::differential_entropy_rate(&idxs, &data.as_array(), fs, nperseg);
    rate_output(py, ptw, avg)
}

#[pyfunction]
fn mutual_information_rate<'py>(
    py: Python<'py>,
    idxs_x: Vec<usize>,
    idxs_y: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    fs: f64,
    nperseg: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    check_welch(
        &[&idxs_x[..], &idxs_y[..]].concat(),
        &data,
        fs,
        nperseg,
        true,
    )?;
    let (ptw, avg) =
        gaussian::mutual_information_rate(&idxs_x, &idxs_y, &data.as_array(), fs, nperseg);
    rate_output(py, ptw, avg)
}

#[pyfunction]
fn total_correlation_rate<'py>(
    py: Python<'py>,
    idxs: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    fs: f64,
    nperseg: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    check_welch(&idxs, &data, fs, nperseg, true)?;
    let (ptw, avg) = gaussian::total_correlation_rate(&idxs, &data.as_array(), fs, nperseg);
    rate_output(py, ptw, avg)
}

#[pyfunction]
fn k_wms_rate<'py>(
    py: Python<'py>,
    idxs: Vec<usize>,
    k: i64,
    data: PyReadonlyArray2<f64>,
    fs: f64,
    nperseg: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    check_welch(&idxs, &data, fs, nperseg, true)?;
    let (ptw, avg) = gaussian::k_wms_rate(&idxs, k, &data.as_array(), fs, nperseg);
    rate_output(py, ptw, avg)
}

#[pyfunction]
fn s_information_rate<'py>(
    py: Python<'py>,
    idxs: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    fs: f64,
    nperseg: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    check_welch(&idxs, &data, fs, nperseg, true)?;
    let (ptw, avg) = gaussian::s_information_rate(&idxs, &data.as_array(), fs, nperseg);
    rate_output(py, ptw, avg)
}

#[pyfunction]
fn dual_total_correlation_rate<'py>(
    py: Python<'py>,
    idxs: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    fs: f64,
    nperseg: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    check_welch(&idxs, &data, fs, nperseg, true)?;
    let (ptw, avg) = gaussian::dual_total_correlation_rate(&idxs, &data.as_array(), fs, nperseg);
    rate_output(py, ptw, avg)
}

#[pyfunction]
fn o_information_rate<'py>(
    py: Python<'py>,
    idxs: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    fs: f64,
    nperseg: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    check_welch(&idxs, &data, fs, nperseg, true)?;
    let (ptw, avg) = gaussian::o_information_rate(&idxs, &data.as_array(), fs, nperseg);
    rate_output(py, ptw, avg)
}

#[pyfunction]
fn irreducible_synergy(cov: PyReadonlyArray2<f64>, inputs: Vec<usize>) -> PyResult<bool> {
    gaussian::irreducible_synergy(&cov.as_array(), &inputs).map_err(err_to_py)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn simulated_annealing_builtin<'py>(
    py: Python<'py>,
    cov: PyReadonlyArray2<f64>,
    objective: &str,
    size: usize,
    temperature: f64,
    cooling_rate: f64,
    min_temperature: f64,
    iters_per_temperature: usize,
    convergence_window: usize,
    convergence_threshold: f64,
    seed: u64,
) -> PyResult<(Vec<usize>, f64, Bound<'py, PyArray1<f64>>)> {
    let obj = objective.to_string();
    let (best_set, best_val, trace) = gaussian::simulated_annealing_with_fn(
        &cov.as_array(),
        |c, idxs| match obj.as_str() {
            "neg_o_information" => Ok(-gaussian::o_information(c, Some(idxs))),
            "o_information" => Ok(gaussian::o_information(c, Some(idxs))),
            "total_correlation" => Ok(gaussian::total_correlation(c, Some(idxs))),
            "dual_total_correlation" => Ok(gaussian::dual_total_correlation(c, Some(idxs))),
            "s_information" => Ok(gaussian::s_information(c, Some(idxs))),
            _ => Err(format!("Unknown builtin objective: {}", obj)),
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
    .map_err(err_to_py)?;
    Ok((best_set, best_val, PyArray1::from_vec(py, trace)))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn simulated_annealing_callback<'py>(
    py: Python<'py>,
    cov: PyReadonlyArray2<f64>,
    cov_obj: Py<PyAny>,
    func: Py<PyAny>,
    size: usize,
    temperature: f64,
    cooling_rate: f64,
    min_temperature: f64,
    iters_per_temperature: usize,
    convergence_window: usize,
    convergence_threshold: f64,
    seed: u64,
) -> PyResult<(Vec<usize>, f64, Bound<'py, PyArray1<f64>>)> {
    let mut py_err: Option<PyErr> = None;
    let res = gaussian::simulated_annealing_with_fn(
        &cov.as_array(),
        |_, idxs| {
            let eval = || -> PyResult<f64> {
                let idx_tup = PyTuple::new(py, idxs.iter().copied())?;
                let arg = PyTuple::new(py, [cov_obj.bind(py).clone(), idx_tup.into_any()])?;
                let res = func.bind(py).call1((arg,))?;
                res.extract::<f64>()
            };
            match eval() {
                Ok(v) => Ok(v),
                Err(e) => {
                    let msg = e.to_string();
                    py_err = Some(e);
                    Err(msg)
                }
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
    );
    match res {
        Ok((best_set, best_val, trace)) => Ok((best_set, best_val, PyArray1::from_vec(py, trace))),
        Err(msg) => Err(py_err.unwrap_or_else(|| err_to_py(msg))),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(estimate_covariance, m)?)?;
    m.add_function(wrap_pyfunction!(covariance_to_correlation, m)?)?;
    m.add_function(wrap_pyfunction!(correlation_to_mutual_information, m)?)?;
    m.add_function(wrap_pyfunction!(copula_transform, m)?)?;
    m.add_function(wrap_pyfunction!(differential_entropy, m)?)?;
    m.add_function(wrap_pyfunction!(local_differential_entropy, m)?)?;
    m.add_function(wrap_pyfunction!(local_differential_entropy_1d, m)?)?;
    m.add_function(wrap_pyfunction!(conditional_entropy, m)?)?;
    m.add_function(wrap_pyfunction!(local_conditional_entropy, m)?)?;
    m.add_function(wrap_pyfunction!(mutual_information, m)?)?;
    m.add_function(wrap_pyfunction!(local_mutual_information, m)?)?;
    m.add_function(wrap_pyfunction!(conditional_mutual_information, m)?)?;
    m.add_function(wrap_pyfunction!(local_conditional_mutual_information, m)?)?;
    m.add_function(wrap_pyfunction!(kullback_leibler_divergence, m)?)?;
    m.add_function(wrap_pyfunction!(local_kullback_leibler_divergence, m)?)?;
    m.add_function(wrap_pyfunction!(total_correlation, m)?)?;
    m.add_function(wrap_pyfunction!(local_total_correlation, m)?)?;
    m.add_function(wrap_pyfunction!(delta_k, m)?)?;
    m.add_function(wrap_pyfunction!(local_delta_k, m)?)?;
    m.add_function(wrap_pyfunction!(s_information, m)?)?;
    m.add_function(wrap_pyfunction!(local_s_information, m)?)?;
    m.add_function(wrap_pyfunction!(dual_total_correlation, m)?)?;
    m.add_function(wrap_pyfunction!(local_dual_total_correlation, m)?)?;
    m.add_function(wrap_pyfunction!(o_information, m)?)?;
    m.add_function(wrap_pyfunction!(local_o_information, m)?)?;
    m.add_function(wrap_pyfunction!(description_complexity, m)?)?;
    m.add_function(wrap_pyfunction!(local_description_complexity, m)?)?;
    m.add_function(wrap_pyfunction!(co_information, m)?)?;
    m.add_function(wrap_pyfunction!(local_co_information, m)?)?;
    m.add_function(wrap_pyfunction!(tse_complexity, m)?)?;
    m.add_function(wrap_pyfunction!(constrained_maximum_entropy_covariance, m)?)?;
    m.add_function(wrap_pyfunction!(connected_information, m)?)?;
    m.add_function(wrap_pyfunction!(local_precompute_sources, m)?)?;
    m.add_function(wrap_pyfunction!(_extended_sources, m)?)?;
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
    m.add_function(wrap_pyfunction!(construct_csd_tensor, m)?)?;
    m.add_function(wrap_pyfunction!(fftfreqs_hz, m)?)?;
    m.add_function(wrap_pyfunction!(differential_entropy_rate, m)?)?;
    m.add_function(wrap_pyfunction!(mutual_information_rate, m)?)?;
    m.add_function(wrap_pyfunction!(total_correlation_rate, m)?)?;
    m.add_function(wrap_pyfunction!(k_wms_rate, m)?)?;
    m.add_function(wrap_pyfunction!(s_information_rate, m)?)?;
    m.add_function(wrap_pyfunction!(dual_total_correlation_rate, m)?)?;
    m.add_function(wrap_pyfunction!(o_information_rate, m)?)?;
    m.add_function(wrap_pyfunction!(irreducible_synergy, m)?)?;
    m.add_function(wrap_pyfunction!(simulated_annealing_builtin, m)?)?;
    m.add_function(wrap_pyfunction!(simulated_annealing_callback, m)?)?;
    Ok(())
}
