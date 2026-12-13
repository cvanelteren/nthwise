//! High-speed multivariate information theory in Rust.
//!
//! `nthwise` provides native implementations of Shannon measures, higher-order
//! interactions (TC, DTC, O-information, S-information, Co-information, TSE
//! complexity, connected information), lattice decompositions (PID, PED, GID,
//! PhiID, `I_dep`, alpha-synergy), dynamical Information Impact and Asymptotic
//! Information ([`impact`]), and scalable embedding-based PID ([`epid`]) across
//! [`discrete`], [`gaussian`], [`knn`], [`neural`], and [`mixed`] estimators.

pub mod core_math;
pub mod kdtree;
pub mod lattices;
pub mod discrete;
pub mod epid;
pub mod gaussian;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod knn;
pub mod neural;
pub mod mixed;
pub mod impact;
mod spectra;

#[cfg(feature = "python")]
mod pybindings;

#[cfg(feature = "python")]
use pyo3::prelude::*;

#[cfg(feature = "python")]
#[pymodule]
fn _core(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    pybindings::register_module(py, m)
}
