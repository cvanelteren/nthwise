pub mod core_math;
pub mod kdtree;
pub mod lattices;
pub mod discrete;
pub mod epid;
pub mod gaussian;
pub mod knn;
pub mod neural;
pub mod mixed;
pub mod impact;

#[cfg(feature = "python")]
mod pybindings;

#[cfg(feature = "python")]
use pyo3::prelude::*;

#[cfg(feature = "python")]
#[pymodule]
fn _core(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    pybindings::register_module(py, m)
}
