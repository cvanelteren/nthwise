use crate::gaussian::{ContinuousPhiIdOutput, ContinuousPidOutput};
use crate::kdtree::KdTree;
use crate::knn;
use crate::pybindings::{atom_to_py, err_to_py, idep_to_py, product_atom_to_py};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, ToPyArray};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

fn check_knn(data: &PyReadonlyArray2<f64>, k: usize, p: f64, indices: &[&[usize]]) -> PyResult<()> {
    knn::check_query(&data.as_array(), k, p, indices).map_err(err_to_py)
}

fn check_prior(
    post: &PyReadonlyArray2<f64>,
    prior: &PyReadonlyArray2<f64>,
    k: usize,
) -> PyResult<()> {
    let q = prior.as_array();
    if post.as_array().nrows() != q.nrows() || k > q.ncols() || q.iter().any(|x| !x.is_finite()) {
        return Err(err_to_py(
            "Prior data need the same variables and at least k finite samples".into(),
        ));
    }
    Ok(())
}

// The public tree utilities use the estimators' metric for finite p.
// In particular, query and count must round a boundary the same way.
type Neighbors<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<usize>>);

#[pyfunction]
fn _neighbors<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    k: usize,
    p: f64,
) -> PyResult<Neighbors<'py>> {
    check_knn(&data, k, p, &[])?;
    let points = data.as_array();
    let tree = KdTree::from_cols(&points);
    let (distances, indices) = tree.query_batch_knn(&points, k + 1, p);
    Ok((distances.to_pyarray(py), indices.to_pyarray(py)))
}

#[pyfunction]
fn _radius_counts<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    queries: PyReadonlyArray2<f64>,
    radii: PyReadonlyArray1<f64>,
    strict: bool,
    p: f64,
) -> PyResult<Bound<'py, PyArray1<usize>>> {
    let points = data.as_array();
    let queries = queries.as_array();
    let radii = radii.as_array();
    if queries.nrows() != points.nrows()
        || points.nrows() == 0
        || queries.ncols() != radii.len()
        || p.is_nan()
        || p < 1.0
        || radii.iter().any(|r| r.is_nan() || *r < 0.0)
        || points.iter().chain(queries.iter()).any(|x| !x.is_finite())
    {
        return Err(err_to_py(
            "Require finite points and queries with matching dimensions, one nonnegative radius per query and p >= 1".into(),
        ));
    }
    let tree = KdTree::from_cols(&points);
    let counts = tree.count_within_radii(&queries, &radii.to_vec(), strict, false, p);
    Ok(PyArray1::from_vec(py, counts))
}

#[pyfunction]
fn differential_entropy<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    k: usize,
    idxs: Option<Vec<usize>>,
    p: f64,
    noise_level: f64,
    seed: u64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    if !noise_level.is_finite() || noise_level < 0.0 {
        return Err(err_to_py(
            "noise_level must be finite and nonnegative".into(),
        ));
    }
    if idxs.is_none() && noise_level == 0.0 {
        let (ptw, avg) =
            knn::differential_entropy_checked_all(&data.as_array(), k, p).map_err(err_to_py)?;
        return Ok((ptw.into_pyarray(py), avg));
    }
    check_knn(&data, k, p, &[idxs.as_deref().unwrap_or_default()])?;
    let (ptw, avg) =
        knn::differential_entropy(&data.as_array(), k, idxs.as_deref(), p, noise_level, seed);
    if !avg.is_finite() {
        return Err(err_to_py(
            "Entropy requires positive finite k-th neighbor radii".into(),
        ));
    }
    Ok((ptw.into_pyarray(py), avg))
}

#[pyfunction]
fn conditional_entropy<'py>(
    py: Python<'py>,
    idxs_x: Vec<usize>,
    idxs_y: Vec<usize>,
    k: usize,
    data: PyReadonlyArray2<f64>,
    p: f64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    check_knn(&data, k, p, &[&idxs_x, &idxs_y])?;
    let (ptw, avg) = knn::conditional_entropy(&idxs_x, &idxs_y, k, &data.as_array(), p);
    if !avg.is_finite() {
        return Err(err_to_py(
            "Conditional entropy requires positive finite k-th neighbor radii".into(),
        ));
    }
    Ok((ptw.into_pyarray(py), avg))
}

#[pyfunction]
fn mutual_information<'py>(
    py: Python<'py>,
    idxs_x: Vec<usize>,
    idxs_y: Vec<usize>,
    k: usize,
    data: PyReadonlyArray2<f64>,
    algorithm: usize,
    p: f64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    let (ptw, avg) = knn::mutual_information(&idxs_x, &idxs_y, k, &data.as_array(), algorithm, p)
        .map_err(err_to_py)?;
    Ok((ptw.into_pyarray(py), avg))
}

#[pyfunction]
fn conditional_mutual_information<'py>(
    py: Python<'py>,
    idxs_x: Vec<usize>,
    idxs_y: Vec<usize>,
    idxs_z: Vec<usize>,
    k: usize,
    data: PyReadonlyArray2<f64>,
    p: f64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    check_knn(&data, k, p, &[&idxs_x, &idxs_y, &idxs_z])?;
    let (ptw, avg) =
        knn::conditional_mutual_information(&idxs_x, &idxs_y, &idxs_z, k, &data.as_array(), p);
    knn::require_finite(avg).map_err(err_to_py)?;
    Ok((ptw.into_pyarray(py), avg))
}

#[pyfunction]
fn kullback_leibler_divergence<'py>(
    py: Python<'py>,
    posterior_data: PyReadonlyArray2<f64>,
    prior_data: PyReadonlyArray2<f64>,
    k: usize,
    p: f64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    let post = posterior_data.as_array();
    let prior = prior_data.as_array();
    if post.nrows() == 0 {
        return Err(err_to_py(
            "KNN requires finite data with at least one variable".into(),
        ));
    }
    let (ptw, avg) = knn::kullback_leibler_divergence(&post, &prior, k, p).map_err(err_to_py)?;
    Ok((PyArray1::from_vec(py, ptw), avg))
}

#[pyfunction]
fn total_correlation<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    k: usize,
    idxs: Option<Vec<usize>>,
    algorithm: usize,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    let (ptw, avg) =
        knn::total_correlation(&data.as_array(), k, idxs.as_deref(), algorithm).map_err(err_to_py)?;
    Ok((ptw.into_pyarray(py), avg))
}

#[pyfunction]
fn dual_total_correlation<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    k: usize,
    idxs: Option<Vec<usize>>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    check_knn(
        &data,
        k,
        f64::INFINITY,
        &[idxs.as_deref().unwrap_or_default()],
    )?;
    let (ptw, avg) = knn::dual_total_correlation(&data.as_array(), k, idxs.as_deref());
    knn::require_finite(avg).map_err(err_to_py)?;
    Ok((ptw.into_pyarray(py), avg))
}

#[pyfunction]
fn s_information<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    k: usize,
    idxs: Option<Vec<usize>>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    check_knn(
        &data,
        k,
        f64::INFINITY,
        &[idxs.as_deref().unwrap_or_default()],
    )?;
    let (ptw, avg) = knn::s_information(&data.as_array(), k, idxs.as_deref());
    knn::require_finite(avg).map_err(err_to_py)?;
    Ok((ptw.into_pyarray(py), avg))
}

#[pyfunction]
fn o_information<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    k: usize,
    idxs: Option<Vec<usize>>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    check_knn(
        &data,
        k,
        f64::INFINITY,
        &[idxs.as_deref().unwrap_or_default()],
    )?;
    let (ptw, avg) = knn::o_information(&data.as_array(), k, idxs.as_deref());
    knn::require_finite(avg).map_err(err_to_py)?;
    Ok((ptw.into_pyarray(py), avg))
}

#[pyfunction]
fn description_complexity<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    k: usize,
    idxs: Option<Vec<usize>>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    check_knn(
        &data,
        k,
        f64::INFINITY,
        &[idxs.as_deref().unwrap_or_default()],
    )?;
    if idxs.as_ref().is_some_and(Vec::is_empty) {
        return Err(err_to_py(
            "Description complexity needs at least one variable".into(),
        ));
    }
    let (ptw, avg) = knn::description_complexity(&data.as_array(), k, idxs.as_deref());
    knn::require_finite(avg).map_err(err_to_py)?;
    Ok((ptw.into_pyarray(py), avg))
}

#[pyfunction]
fn co_information<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    k: usize,
    idxs: Option<Vec<usize>>,
    p: f64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    crate::core_math::check_subset_size(
        idxs.as_ref().map_or(data.as_array().nrows(), Vec::len),
        None,
    )
    .map_err(err_to_py)?;
    check_knn(&data, k, p, &[idxs.as_deref().unwrap_or_default()])?;
    let (ptw, avg) = knn::co_information(&data.as_array(), k, idxs.as_deref(), p);
    knn::require_finite(avg).map_err(err_to_py)?;
    Ok((ptw.into_pyarray(py), avg))
}

#[pyfunction]
fn tse_complexity(
    data: PyReadonlyArray2<f64>,
    k: usize,
    num_samples: usize,
    idxs: Option<Vec<usize>>,
    algorithm: usize,
    seed: u64,
) -> PyResult<f64> {
    check_knn(&data, k, f64::INFINITY, &[idxs.as_deref().unwrap_or_default()])?;
    knn::tse_complexity(&data.as_array(), k, num_samples, idxs.as_deref(), algorithm, seed)
        .map_err(err_to_py)
}

#[pyfunction]
fn connected_information(
    data: PyReadonlyArray2<f64>,
    k: usize,
    idxs: Option<Vec<usize>>,
    maximum_order: Option<usize>,
    n_bins: Option<usize>,
) -> PyResult<Vec<f64>> {
    check_knn(
        &data,
        k,
        f64::INFINITY,
        &[idxs.as_deref().unwrap_or_default()],
    )?;
    knn::connected_information(&data.as_array(), k, idxs.as_deref(), maximum_order, n_bins)
        .map_err(err_to_py)
}

#[pyfunction]
fn local_precompute_sources<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    k: usize,
    p: f64,
) -> PyResult<Bound<'py, PyDict>> {
    check_knn(&data, k, p, &[])?;
    let map = knn::checked_local_sources(&data.as_array(), k, p).map_err(err_to_py)?;
    let out = PyDict::new(py);
    for (s, v) in map {
        out.set_item(PyTuple::new(py, s.iter().copied())?, v.into_pyarray(py))?;
    }
    Ok(out)
}

#[pyfunction]
fn partial_entropy_decomposition<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    k: usize,
    inputs: Option<Vec<usize>>,
    p: f64,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    check_knn(&data, k, p, &[inputs.as_deref().unwrap_or_default()])?;
    let (ptw, avg) =
        knn::partial_entropy_decomposition(&data.as_array(), k, inputs.as_deref(), p)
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
    data: PyReadonlyArray2<f64>,
    k: usize,
    redundancy_function: &str,
    algorithm: usize,
    p: f64,
) -> PyResult<Py<PyAny>> {
    check_knn(&data, k, p, &[&inputs, &target])?;
    let out = knn::partial_information_decomposition(
        &inputs,
        &target,
        &data.as_array(),
        k,
        redundancy_function,
        algorithm,
        p,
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
    data: PyReadonlyArray2<f64>,
    k: usize,
    redundancy_function: &str,
    algorithm: usize,
    p: f64,
) -> PyResult<Py<PyAny>> {
    check_knn(&data, k, p, &[&inputs, &target])?;
    let out = knn::integrated_information_decomposition(
        &inputs,
        &target,
        &data.as_array(),
        k,
        redundancy_function,
        algorithm,
        p,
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
fn generalized_information_decomposition<'py>(
    py: Python<'py>,
    inputs: Vec<usize>,
    posterior_data: PyReadonlyArray2<f64>,
    prior_data: PyReadonlyArray2<f64>,
    k: usize,
    p: f64,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    check_knn(&posterior_data, k, p, &[&inputs])?;
    check_prior(&posterior_data, &prior_data, k)?;
    let (ptw, avg) = knn::generalized_information_decomposition(
        &inputs,
        &posterior_data.as_array(),
        &prior_data.as_array(),
        k,
        p,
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
    data: PyReadonlyArray2<f64>,
    k: usize,
    algorithm: usize,
    p: f64,
    n_bins: Option<usize>,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    check_knn(&data, k, p, &[&target, &input_0, &input_1])?;
    let res = knn::idep_partial_information_decomposition(
        &input_0,
        &input_1,
        &target,
        &data.as_array(),
        k,
        algorithm,
        p,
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
    data: PyReadonlyArray2<f64>,
    k: usize,
    idxs: Option<Vec<usize>>,
    alpha: usize,
    num_samples: Option<usize>,
    definition: &str,
    p: f64,
    seed: u64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    check_knn(&data, k, p, &[idxs.as_deref().unwrap_or_default()])?;
    let (ptw, avg) = knn::alpha_synergistic_entropy(
        &data.as_array(),
        k,
        idxs.as_deref(),
        alpha,
        num_samples,
        definition,
        p,
        seed,
    )
    .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn partial_entropy_spectra<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    k: usize,
    idxs: Option<Vec<usize>>,
    num_samples: Option<usize>,
    definition: &str,
    p: f64,
    seed: u64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Vec<f64>)> {
    check_knn(&data, k, p, &[idxs.as_deref().unwrap_or_default()])?;
    let (ptw, avg) = knn::partial_entropy_spectra(
        &data.as_array(),
        k,
        idxs.as_deref(),
        num_samples,
        definition,
        p,
        seed,
    )
    .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn partial_kullback_leibler_spectra<'py>(
    py: Python<'py>,
    posterior_data: PyReadonlyArray2<f64>,
    prior_data: PyReadonlyArray2<f64>,
    k: usize,
    idxs: Option<Vec<usize>>,
    num_samples: Option<usize>,
    definition: &str,
    p: f64,
    seed: u64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Vec<f64>)> {
    check_knn(
        &posterior_data,
        k,
        p,
        &[idxs.as_deref().unwrap_or_default()],
    )?;
    check_prior(&posterior_data, &prior_data, k)?;
    let (ptw, avg) = knn::partial_kullback_leibler_spectra(
        &posterior_data.as_array(),
        &prior_data.as_array(),
        k,
        idxs.as_deref(),
        num_samples,
        definition,
        p,
        seed,
    )
    .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn partial_total_correlation_spectra<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f64>,
    k: usize,
    idxs: Option<Vec<usize>>,
    num_samples: Option<usize>,
    definition: &str,
    p: f64,
    seed: u64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Vec<f64>)> {
    check_knn(&data, k, p, &[idxs.as_deref().unwrap_or_default()])?;
    let (ptw, avg) = knn::partial_total_correlation_spectra(
        &data.as_array(),
        k,
        idxs.as_deref(),
        num_samples,
        definition,
        p,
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
    k: usize,
    num_samples: Option<usize>,
    definition: &str,
    p: f64,
    seed: u64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Vec<f64>)> {
    check_knn(&data, k, p, &[&inputs, &target])?;
    let (ptw, avg) = knn::partial_information_spectra(
        &inputs,
        &target,
        &data.as_array(),
        k,
        num_samples,
        definition,
        p,
        seed,
    )
    .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
fn sample_entropy(
    idx: usize,
    data: PyReadonlyArray2<f64>,
    m: usize,
    r: f64,
    normalize_r: bool,
    norm: f64,
) -> PyResult<f64> {
    if m == 0
        || !r.is_finite()
        || r < 0.0
        || norm.is_nan()
        || norm < 1.0
        || [idx].iter().any(|&i| i >= data.as_array().nrows())
        || data.as_array().iter().any(|v| !v.is_finite())
    {
        return Err(err_to_py(
            "Require valid rows, finite data, m >= 1, r >= 0 and norm >= 1".into(),
        ));
    }
    Ok(knn::sample_entropy(
        idx,
        &data.as_array(),
        m,
        r,
        normalize_r,
        norm,
    ))
}

#[pyfunction]
fn cross_sample_entropy(
    idx_x: usize,
    idx_y: usize,
    data: PyReadonlyArray2<f64>,
    m: usize,
    r: f64,
    norm: f64,
) -> PyResult<f64> {
    if m == 0
        || !r.is_finite()
        || r < 0.0
        || norm.is_nan()
        || norm < 1.0
        || [idx_x, idx_y].iter().any(|&i| i >= data.as_array().nrows())
        || data.as_array().iter().any(|v| !v.is_finite())
    {
        return Err(err_to_py(
            "Require valid rows, finite data, m >= 1, r >= 0 and norm >= 1".into(),
        ));
    }
    Ok(knn::cross_sample_entropy(
        idx_x,
        idx_y,
        &data.as_array(),
        m,
        r,
        norm,
    ))
}

#[pyfunction]
fn differential_entropy_rate<'py>(
    py: Python<'py>,
    idxs: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    k: usize,
    lag: usize,
    p: f64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    check_knn(&data, k, p, &[&idxs])?;
    if lag == 0 || k >= data.as_array().ncols().saturating_sub(lag) {
        return Err(err_to_py("Require lag >= 1 and k < n_samples - lag".into()));
    }
    let (ptw, avg) =
        knn::differential_entropy_rate(&idxs, &data.as_array(), k, lag, p).map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
fn mutual_information_rate<'py>(
    py: Python<'py>,
    idxs_x: Vec<usize>,
    idxs_y: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    k: usize,
    lag: usize,
    p: f64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    check_knn(&data, k, p, &[&idxs_x, &idxs_y])?;
    if lag == 0 || k >= data.as_array().ncols().saturating_sub(lag) {
        return Err(err_to_py("Require lag >= 1 and k < n_samples - lag".into()));
    }
    let (ptw, avg) = knn::mutual_information_rate(&idxs_x, &idxs_y, &data.as_array(), k, lag, p)
        .map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
fn total_correlation_rate<'py>(
    py: Python<'py>,
    idxs: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    k: usize,
    lag: usize,
    p: f64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    check_knn(&data, k, p, &[&idxs])?;
    if lag == 0 || k >= data.as_array().ncols().saturating_sub(lag) {
        return Err(err_to_py("Require lag >= 1 and k < n_samples - lag".into()));
    }
    let (ptw, avg) =
        knn::total_correlation_rate(&idxs, &data.as_array(), k, lag, p).map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
fn dual_total_correlation_rate<'py>(
    py: Python<'py>,
    idxs: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    k: usize,
    lag: usize,
    p: f64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    check_knn(&data, k, p, &[&idxs])?;
    if lag == 0 || k >= data.as_array().ncols().saturating_sub(lag) {
        return Err(err_to_py("Require lag >= 1 and k < n_samples - lag".into()));
    }
    let (ptw, avg) =
        knn::dual_total_correlation_rate(&idxs, &data.as_array(), k, lag, p).map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
fn s_information_rate<'py>(
    py: Python<'py>,
    idxs: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    k: usize,
    lag: usize,
    p: f64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    check_knn(&data, k, p, &[&idxs])?;
    if lag == 0 || k >= data.as_array().ncols().saturating_sub(lag) {
        return Err(err_to_py("Require lag >= 1 and k < n_samples - lag".into()));
    }
    let (ptw, avg) =
        knn::s_information_rate(&idxs, &data.as_array(), k, lag, p).map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

#[pyfunction]
fn o_information_rate<'py>(
    py: Python<'py>,
    idxs: Vec<usize>,
    data: PyReadonlyArray2<f64>,
    k: usize,
    lag: usize,
    p: f64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    check_knn(&data, k, p, &[&idxs])?;
    if lag == 0 || k >= data.as_array().ncols().saturating_sub(lag) {
        return Err(err_to_py("Require lag >= 1 and k < n_samples - lag".into()));
    }
    let (ptw, avg) =
        knn::o_information_rate(&idxs, &data.as_array(), k, lag, p).map_err(err_to_py)?;
    Ok((ptw.to_pyarray(py), avg))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_neighbors, m)?)?;
    m.add_function(wrap_pyfunction!(_radius_counts, m)?)?;
    m.add_function(wrap_pyfunction!(differential_entropy, m)?)?;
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
    m.add_function(wrap_pyfunction!(local_precompute_sources, m)?)?;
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
    m.add_function(wrap_pyfunction!(sample_entropy, m)?)?;
    m.add_function(wrap_pyfunction!(cross_sample_entropy, m)?)?;
    m.add_function(wrap_pyfunction!(differential_entropy_rate, m)?)?;
    m.add_function(wrap_pyfunction!(mutual_information_rate, m)?)?;
    m.add_function(wrap_pyfunction!(total_correlation_rate, m)?)?;
    m.add_function(wrap_pyfunction!(dual_total_correlation_rate, m)?)?;
    m.add_function(wrap_pyfunction!(s_information_rate, m)?)?;
    m.add_function(wrap_pyfunction!(o_information_rate, m)?)?;
    Ok(())
}
