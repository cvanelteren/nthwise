use crate::gpu;
use crate::pybindings::err_to_py;
use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

#[pyfunction]
fn devices() -> Vec<String> {
    gpu::devices()
}

#[pyclass(module = "nthwise._core.gpu")]
struct TemplateCounter(gpu::TemplateCounter);

#[pymethods]
impl TemplateCounter {
    #[new]
    #[pyo3(signature = (device=None))]
    fn new(device: Option<&str>) -> PyResult<Self> {
        if device == Some("cpu") {
            return Ok(Self(gpu::TemplateCounter::cpu()));
        }
        gpu::TemplateCounter::new(device)
            .map(Self)
            .map_err(PyRuntimeError::new_err)
    }

    #[getter]
    fn device(&self) -> &str {
        self.0.device()
    }

    fn sample_entropy(
        &mut self,
        data: PyReadonlyArray1<f64>,
        r: f64,
        normalize_r: bool,
    ) -> PyResult<f64> {
        self.0
            .sample_entropy(data.as_slice()?, r, normalize_r)
            .map_err(err_to_py)
    }

    fn cross_sample_entropy(
        &mut self,
        x: PyReadonlyArray1<f64>,
        y: PyReadonlyArray1<f64>,
        r: f64,
    ) -> PyResult<f64> {
        self.0
            .cross_sample_entropy(x.as_slice()?, y.as_slice()?, r)
            .map_err(err_to_py)
    }
}

pub fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "gpu")?;
    m.add_function(wrap_pyfunction!(devices, &m)?)?;
    m.add_class::<TemplateCounter>()?;
    parent.add_submodule(&m)
}
