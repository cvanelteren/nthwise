mod py_discrete;
mod py_epid;
mod py_gaussian;
#[cfg(feature = "gpu")]
mod py_gpu;
mod py_impact;
mod py_knn;
mod py_mixed;
mod py_neural;

use crate::discrete::IDepResult;
use crate::lattices::{self, Atom, ProductAtom};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

pub fn err_to_py(e: String) -> PyErr {
    PyValueError::new_err(e)
}

pub fn atom_to_py<'py>(py: Python<'py>, atom: &Atom) -> PyResult<Bound<'py, PyTuple>> {
    let inner: Vec<Bound<'py, PyTuple>> = atom
        .iter()
        .map(|s| PyTuple::new(py, s.iter().copied()))
        .collect::<PyResult<_>>()?;
    PyTuple::new(py, inner)
}

pub fn product_atom_to_py<'py>(
    py: Python<'py>,
    patom: &ProductAtom,
) -> PyResult<Bound<'py, PyTuple>> {
    let a = atom_to_py(py, &patom.0)?;
    let b = atom_to_py(py, &patom.1)?;
    PyTuple::new(py, [a, b])
}

pub fn idep_to_py<'py>(py: Python<'py>, r: IDepResult) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("unq0", r.unq0)?;
    d.set_item("unq1", r.unq1)?;
    d.set_item("red", r.red)?;
    d.set_item("syn", r.syn)?;
    Ok(d)
}

#[pyfunction]
fn build_single_lattice_py<'py>(py: Python<'py>, num_inputs: usize) -> PyResult<Bound<'py, PyDict>> {
    let lat = lattices::build_single_lattice(num_inputs).map_err(err_to_py)?;
    let out = PyDict::new(py);
    let atoms_py = PyList::empty(py);
    for a in &lat.atoms {
        atoms_py.append(atom_to_py(py, a)?)?;
    }
    out.set_item("atoms", atoms_py)?;
    out.set_item("descendants", lat.descendants)?;
    out.set_item("children", lat.children)?;
    out.set_item("distance_from_top", lat.distance_from_top)?;
    out.set_item("top_idx", lat.top_idx)?;
    out.set_item("bottom_idx", lat.bottom_idx)?;
    Ok(out)
}

#[pyfunction]
fn build_product_lattice_py<'py>(
    py: Python<'py>,
    num_inputs: usize,
    num_target: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let l1 = lattices::build_single_lattice(num_inputs).map_err(err_to_py)?;
    let l2 = lattices::build_single_lattice(num_target).map_err(err_to_py)?;
    let lat = lattices::build_product_lattice(&l1, &l2);
    let out = PyDict::new(py);
    let atoms_py = PyList::empty(py);
    for a in &lat.atoms {
        atoms_py.append(product_atom_to_py(py, a)?)?;
    }
    out.set_item("atoms", atoms_py)?;
    out.set_item("descendants", lat.descendants)?;
    out.set_item("children", lat.children)?;
    out.set_item("distance_from_top", lat.distance_from_top)?;
    out.set_item("top_idx", lat.top_idx)?;
    out.set_item("bottom_idx", lat.bottom_idx)?;
    Ok(out)
}

pub fn register_module(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(feature = "gpu")]
    py_gpu::register(py, m)?;
    let lat_mod = PyModule::new(py, "lattices")?;
    lat_mod.add_function(wrap_pyfunction!(build_single_lattice_py, &lat_mod)?)?;
    lat_mod.add_function(wrap_pyfunction!(build_product_lattice_py, &lat_mod)?)?;
    m.add_submodule(&lat_mod)?;

    let disc_mod = PyModule::new(py, "discrete")?;
    py_discrete::register(&disc_mod)?;
    m.add_submodule(&disc_mod)?;

    let gauss_mod = PyModule::new(py, "gaussian")?;
    py_gaussian::register(&gauss_mod)?;
    m.add_submodule(&gauss_mod)?;

    let knn_mod = PyModule::new(py, "knn")?;
    py_knn::register(&knn_mod)?;
    m.add_submodule(&knn_mod)?;

    let neural_mod = PyModule::new(py, "neural")?;
    py_neural::register(&neural_mod)?;
    m.add_submodule(&neural_mod)?;

    let mixed_mod = PyModule::new(py, "mixed")?;
    py_mixed::register(&mixed_mod)?;
    m.add_submodule(&mixed_mod)?;

    let impact_mod = PyModule::new(py, "impact")?;
    py_impact::register(&impact_mod)?;
    m.add_submodule(&impact_mod)?;

    let epid_mod = PyModule::new(py, "epid")?;
    py_epid::register(&epid_mod)?;
    m.add_submodule(&epid_mod)?;

    Ok(())
}
