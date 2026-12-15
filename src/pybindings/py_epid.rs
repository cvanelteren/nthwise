use crate::epid::{self, AcibResult, EpidNetworkResult, EpidPairResult};
use crate::pybindings::err_to_py;
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, ToPyArray};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::borrow::Cow;
use std::collections::HashMap;

fn slice_1d<'a, T: Copy + numpy::Element>(arr: &'a PyReadonlyArray1<'_, T>) -> Cow<'a, [T]> {
    match arr.as_slice() {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(arr.as_array().to_vec()),
    }
}

fn acib_to_py<'py>(py: Python<'py>, r: AcibResult) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("embedding", r.embedding.to_pyarray(py))?;
    d.set_item("k_realized", r.k_realized)?;
    d.set_item("n_unique_remainder", r.n_unique_remainder)?;
    d.set_item("cmi_full", r.cmi_full)?;
    d.set_item("cmi_embedded", r.cmi_embedded)?;
    d.set_item("relative_cmi_loss", r.relative_cmi_loss)?;
    d.set_item("mi_rem_full", r.mi_rem_full)?;
    d.set_item("mi_rem_embedded", r.mi_rem_embedded)?;
    Ok(d)
}

fn epid_pair_to_py<'py>(py: Python<'py>, r: EpidPairResult) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("source_idx", r.source_idx)?;
    d.set_item("target_idx", r.target_idx)?;
    d.set_item("redundant", r.redundant)?;
    d.set_item("unique_source", r.unique_source)?;
    d.set_item("unique_remainder", r.unique_remainder)?;
    d.set_item("synergistic", r.synergistic)?;
    d.set_item("total_mi", r.total_mi)?;
    d.set_item("target_entropy", r.target_entropy)?;
    let shares = PyDict::new(py);
    shares.set_item("redundant", r.share_redundant)?;
    shares.set_item("unique_source", r.share_unique_source)?;
    shares.set_item("unique_remainder", r.share_unique_remainder)?;
    shares.set_item("synergistic", r.share_synergistic)?;
    d.set_item("shares", shares)?;
    d.set_item("cmi", r.cmi)?;
    d.set_item("ncmi", r.ncmi)?;
    d.set_item("cmi_embedded", r.cmi_embedded)?;
    d.set_item("relative_cmi_loss", r.relative_cmi_loss)?;
    d.set_item("k_realized", r.k_realized)?;
    d.set_item("embedding", r.embedding.to_pyarray(py))?;
    Ok(d)
}

fn epid_network_to_py<'py>(py: Python<'py>, r: EpidNetworkResult) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("redundant", r.redundant.to_pyarray(py))?;
    d.set_item("unique_source", r.unique_source.to_pyarray(py))?;
    d.set_item("unique_remainder", r.unique_remainder.to_pyarray(py))?;
    d.set_item("synergistic", r.synergistic.to_pyarray(py))?;
    d.set_item("total_mi", r.total_mi.to_pyarray(py))?;
    d.set_item("share_redundant", r.share_redundant.to_pyarray(py))?;
    d.set_item("share_unique_source", r.share_unique_source.to_pyarray(py))?;
    d.set_item("share_unique_remainder", r.share_unique_remainder.to_pyarray(py))?;
    d.set_item("share_synergistic", r.share_synergistic.to_pyarray(py))?;
    d.set_item("cmi", r.cmi.to_pyarray(py))?;
    d.set_item("ncmi", r.ncmi.to_pyarray(py))?;
    d.set_item("k_realized", r.k_realized.to_pyarray(py))?;
    Ok(d)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn acib_embedding<'py>(
    py: Python<'py>,
    source: PyReadonlyArray1<i64>,
    target: PyReadonlyArray1<i64>,
    remainder: PyReadonlyArray2<i64>,
    k_max: usize,
    k_min: usize,
    alpha: f64,
    loss_tol: f64,
    max_iter: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let src = slice_1d(&source);
    let tgt = slice_1d(&target);
    let res = epid::acib_embedding(
        &src,
        &tgt,
        &remainder.as_array(),
        k_max,
        k_min,
        alpha,
        loss_tol,
        max_iter,
    )
    .map_err(err_to_py)?;
    acib_to_py(py, res)
}

#[pyfunction]
fn cap_cardinality<'py>(
    py: Python<'py>,
    vals: PyReadonlyArray1<i64>,
    max_card: usize,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let v = slice_1d(&vals);
    Ok(epid::cap_cardinality(&v, max_card).to_pyarray(py))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn epid_pair<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<i64>,
    source_idx: usize,
    target_idx: usize,
    remainder_idxs: Option<Vec<usize>>,
    max_remainder_vars: Option<usize>,
    redundancy: &str,
    k_max: usize,
    k_min: usize,
    alpha: f64,
    loss_tol: f64,
    max_iter: usize,
    max_cardinality: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let res = epid::epid_pair(
        &data.as_array(),
        source_idx,
        target_idx,
        remainder_idxs.as_deref(),
        max_remainder_vars,
        redundancy,
        k_max,
        k_min,
        alpha,
        loss_tol,
        max_iter,
        max_cardinality,
    )
    .map_err(err_to_py)?;
    epid_pair_to_py(py, res)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn epid_network<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<i64>,
    max_remainder_vars: Option<usize>,
    redundancy: &str,
    k_max: usize,
    k_min: usize,
    alpha: f64,
    loss_tol: f64,
    max_iter: usize,
    max_cardinality: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let res = epid::epid_network(
        &data.as_array(),
        max_remainder_vars,
        redundancy,
        k_max,
        k_min,
        alpha,
        loss_tol,
        max_iter,
        max_cardinality,
    )
    .map_err(err_to_py)?;
    epid_network_to_py(py, res)
}

#[pyfunction]
fn amalgamate_multivariate_pid<'py>(
    py: Python<'py>,
    atoms: Vec<(Vec<Vec<usize>>, f64)>,
    focal_idx: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let map: HashMap<Vec<Vec<usize>>, f64> = atoms.into_iter().collect();
    let (unq_s, unq_r, red, syn) = epid::amalgamate_multivariate_pid(&map, focal_idx);
    let d = PyDict::new(py);
    d.set_item("unique_source", unq_s)?;
    d.set_item("unique_remainder", unq_r)?;
    d.set_item("redundant", red)?;
    d.set_item("synergistic", syn)?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(acib_embedding, m)?)?;
    m.add_function(wrap_pyfunction!(cap_cardinality, m)?)?;
    m.add_function(wrap_pyfunction!(epid_pair, m)?)?;
    m.add_function(wrap_pyfunction!(epid_network, m)?)?;
    m.add_function(wrap_pyfunction!(amalgamate_multivariate_pid, m)?)?;
    Ok(())
}
