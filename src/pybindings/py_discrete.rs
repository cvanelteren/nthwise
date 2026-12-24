use crate::core_math::check_indices;
use crate::discrete::{self, DirichletPrior, DiscreteDist, State};
use crate::pybindings::{atom_to_py, err_to_py, idep_to_py, product_atom_to_py};
use numpy::PyReadonlyArray2;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

type LocalInformation = (Vec<(State, f64)>, f64);

fn dist_from_vecs(states: Vec<Vec<i64>>, probs: Vec<f64>) -> PyResult<DiscreteDist> {
    if states.len() != probs.len() {
        return Err(err_to_py(
            "states and probs must have the same length.".into(),
        ));
    }
    if let Some(first) = states.first() {
        let width = first.len();
        if states.iter().any(|s| s.len() != width) {
            return Err(err_to_py(
                "All states must have the same number of variables.".into(),
            ));
        }
    }
    let pairs: Vec<(State, f64)> = states.into_iter().zip(probs).collect();
    Ok(DiscreteDist::from_pairs(pairs))
}

fn state_to_py<'py>(py: Python<'py>, s: &[i64]) -> PyResult<Bound<'py, PyTuple>> {
    PyTuple::new(py, s.iter().copied())
}

fn dist_to_py_pairs(dist: DiscreteDist) -> (Vec<Vec<i64>>, Vec<f64>) {
    (dist.states, dist.probs)
}

#[pyfunction]
fn shannon_entropy(
    states: Vec<Vec<i64>>,
    probs: Vec<f64>,
) -> PyResult<(Vec<(Vec<i64>, f64)>, f64)> {
    let dist = dist_from_vecs(states, probs)?;
    let (ptw, avg) = discrete::shannon_entropy(&dist);
    Ok((ptw.into_iter().collect(), avg))
}

#[pyfunction]
fn conditional_entropy(
    idxs_x: Vec<usize>,
    idxs_y: Vec<usize>,
    states: Vec<Vec<i64>>,
    probs: Vec<f64>,
) -> PyResult<(Vec<((Vec<i64>, Vec<i64>), f64)>, f64)> {
    let dist = dist_from_vecs(states, probs)?;
    check_indices(dist.n_vars, &[&idxs_x, &idxs_y]).map_err(err_to_py)?;
    let (ptw, avg) = discrete::conditional_entropy(&idxs_x, &idxs_y, &dist);
    Ok((ptw.into_iter().collect(), avg))
}

#[pyfunction]
fn mutual_information(
    idxs_x: Vec<usize>,
    idxs_y: Vec<usize>,
    states: Vec<Vec<i64>>,
    probs: Vec<f64>,
) -> PyResult<(Vec<((Vec<i64>, Vec<i64>), f64)>, f64)> {
    let dist = dist_from_vecs(states, probs)?;
    check_indices(dist.n_vars, &[&idxs_x, &idxs_y]).map_err(err_to_py)?;
    let (ptw, avg) = discrete::mutual_information(&idxs_x, &idxs_y, &dist);
    Ok((ptw.into_iter().collect(), avg))
}

#[pyfunction]
fn conditional_mutual_information(
    idxs_x: Vec<usize>,
    idxs_y: Vec<usize>,
    idxs_z: Vec<usize>,
    states: Vec<Vec<i64>>,
    probs: Vec<f64>,
) -> PyResult<(Vec<((Vec<i64>, Vec<i64>, Vec<i64>), f64)>, f64)> {
    let dist = dist_from_vecs(states, probs)?;
    check_indices(dist.n_vars, &[&idxs_x, &idxs_y, &idxs_z]).map_err(err_to_py)?;
    let (ptw, avg) = discrete::conditional_mutual_information(&idxs_x, &idxs_y, &idxs_z, &dist);
    Ok((ptw.into_iter().collect(), avg))
}

#[pyfunction]
fn kullback_leibler_divergence(
    post_states: Vec<Vec<i64>>,
    post_probs: Vec<f64>,
    prior_states: Vec<Vec<i64>>,
    prior_probs: Vec<f64>,
) -> PyResult<(Vec<(Vec<i64>, f64)>, f64)> {
    let post = dist_from_vecs(post_states, post_probs)?;
    let prior = dist_from_vecs(prior_states, prior_probs)?;
    let (ptw, avg) = discrete::kullback_leibler_divergence(&post, &prior).map_err(err_to_py)?;
    Ok((ptw.into_iter().collect(), avg))
}

#[pyfunction]
fn total_correlation(
    states: Vec<Vec<i64>>,
    probs: Vec<f64>,
) -> PyResult<(Vec<(Vec<i64>, f64)>, f64)> {
    let dist = dist_from_vecs(states, probs)?;
    let (ptw, avg) = discrete::total_correlation(&dist);
    Ok((ptw.into_iter().collect(), avg))
}

#[pyfunction]
fn delta_k(
    k: i64,
    states: Vec<Vec<i64>>,
    probs: Vec<f64>,
) -> PyResult<(Vec<(Vec<i64>, f64)>, f64)> {
    let dist = dist_from_vecs(states, probs)?;
    let (ptw, avg) = discrete::delta_k(k, &dist);
    Ok((ptw.into_iter().collect(), avg))
}

#[pyfunction]
fn s_information(
    states: Vec<Vec<i64>>,
    probs: Vec<f64>,
) -> PyResult<(Vec<(Vec<i64>, f64)>, f64)> {
    let dist = dist_from_vecs(states, probs)?;
    let (ptw, avg) = discrete::s_information(&dist);
    Ok((ptw.into_iter().collect(), avg))
}

#[pyfunction]
fn dual_total_correlation(
    states: Vec<Vec<i64>>,
    probs: Vec<f64>,
) -> PyResult<(Vec<(Vec<i64>, f64)>, f64)> {
    let dist = dist_from_vecs(states, probs)?;
    let (ptw, avg) = discrete::dual_total_correlation(&dist);
    Ok((ptw.into_iter().collect(), avg))
}

#[pyfunction]
fn o_information(
    states: Vec<Vec<i64>>,
    probs: Vec<f64>,
) -> PyResult<(Vec<(Vec<i64>, f64)>, f64)> {
    let dist = dist_from_vecs(states, probs)?;
    let (ptw, avg) = discrete::o_information(&dist);
    Ok((ptw.into_iter().collect(), avg))
}

#[pyfunction]
fn description_complexity(
    states: Vec<Vec<i64>>,
    probs: Vec<f64>,
) -> PyResult<(Vec<(Vec<i64>, f64)>, f64)> {
    let dist = dist_from_vecs(states, probs)?;
    let (ptw, avg) = discrete::description_complexity(&dist);
    Ok((ptw.into_iter().collect(), avg))
}

#[pyfunction]
fn co_information(states: Vec<Vec<i64>>, probs: Vec<f64>) -> PyResult<LocalInformation> {
    let dist = dist_from_vecs(states, probs)?;
    crate::core_math::check_subset_size(dist.n_vars, None).map_err(err_to_py)?;
    let (ptw, avg) = discrete::co_information(&dist);
    Ok((ptw.into_iter().collect(), avg))
}

#[pyfunction]
fn tse_complexity(
    states: Vec<Vec<i64>>,
    probs: Vec<f64>,
    num_samples: usize,
    seed: u64,
) -> PyResult<f64> {
    let dist = dist_from_vecs(states, probs)?;
    Ok(discrete::tse_complexity(&dist, num_samples, seed))
}

#[pyfunction]
fn constrained_maximum_entropy_distributions(
    states: Vec<Vec<i64>>,
    probs: Vec<f64>,
    marginal_constraints: Option<Vec<Vec<usize>>>,
    order: Option<usize>,
    max_iters: usize,
    tol: f64,
) -> PyResult<(Vec<Vec<i64>>, Vec<f64>)> {
    let dist = dist_from_vecs(states, probs)?;
    let me = discrete::constrained_maximum_entropy_distributions(
        &dist,
        marginal_constraints.as_deref(),
        order,
        max_iters,
        tol,
    )
    .map_err(err_to_py)?;
    Ok(dist_to_py_pairs(me))
}

#[pyfunction]
fn connected_information(
    states: Vec<Vec<i64>>,
    probs: Vec<f64>,
    maximum_order: Option<usize>,
) -> PyResult<Vec<f64>> {
    let dist = dist_from_vecs(states, probs)?;
    discrete::connected_information(&dist, maximum_order).map_err(err_to_py)
}

#[pyfunction]
fn partial_entropy_decomposition<'py>(
    py: Python<'py>,
    states: Vec<Vec<i64>>,
    probs: Vec<f64>,
    redundancy_function: &str,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    let dist = dist_from_vecs(states, probs)?;
    let (ptw, atoms, avg) =
        discrete::partial_entropy_decomposition_indexed(&dist, redundancy_function)
            .map_err(err_to_py)?;
    let avg_py = PyDict::new(py);
    let mut keys = Vec::with_capacity(atoms.len());
    for (a, v) in atoms.iter().zip(avg) {
        let key = atom_to_py(py, a)?;
        avg_py.set_item(&key, v)?;
        keys.push(key);
    }
    let ptw_py = PyDict::new(py);
    for (s, vals) in ptw {
        let inner = PyDict::new(py);
        for (key, v) in keys.iter().zip(vals) {
            inner.set_item(key, v)?;
        }
        ptw_py.set_item(state_to_py(py, &s)?, inner)?;
    }
    Ok((ptw_py, avg_py))
}

#[pyfunction]
fn partial_information_decomposition<'py>(
    py: Python<'py>,
    inputs: Vec<usize>,
    target: Vec<usize>,
    states: Vec<Vec<i64>>,
    probs: Vec<f64>,
    redundancy_function: &str,
) -> PyResult<(Option<Bound<'py, PyDict>>, Bound<'py, PyDict>)> {
    let dist = dist_from_vecs(states, probs)?;
    let (ptw_opt, avg) =
        discrete::partial_information_decomposition(&inputs, &target, &dist, redundancy_function)
            .map_err(err_to_py)?;
    // The local dictionaries all have the same immutable antichain keys.
    // Convert each tuple only once, keeping the values separate per state.
    let avg_py = PyDict::new(py);
    let mut keys = rustc_hash::FxHashMap::default();
    for (a, v) in avg {
        let key = atom_to_py(py, &a)?;
        avg_py.set_item(&key, v)?;
        if ptw_opt.is_some() {
            keys.insert(a, key);
        }
    }
    let ptw_py = match ptw_opt {
        None => None,
        Some(ptw) => {
            let d = PyDict::new(py);
            for ((si, st), atom_vals) in ptw {
                let inner = PyDict::new(py);
                for (a, v) in atom_vals {
                    inner.set_item(&keys[&a], v)?;
                }
                let key = PyTuple::new(py, [state_to_py(py, &si)?, state_to_py(py, &st)?])?;
                d.set_item(key, inner)?;
            }
            Some(d)
        }
    };
    Ok((ptw_py, avg_py))
}

#[pyfunction]
fn integrated_information_decomposition<'py>(
    py: Python<'py>,
    inputs: Vec<usize>,
    target: Vec<usize>,
    states: Vec<Vec<i64>>,
    probs: Vec<f64>,
    redundancy_function: &str,
) -> PyResult<(Option<Bound<'py, PyDict>>, Bound<'py, PyDict>)> {
    let dist = dist_from_vecs(states, probs)?;
    let (ptw_opt, avg) = discrete::integrated_information_decomposition(
        &inputs,
        &target,
        &dist,
        redundancy_function,
    )
    .map_err(err_to_py)?;
    let avg_py = PyDict::new(py);
    let mut keys = Vec::with_capacity(avg.len());
    for (a, v) in avg {
        let key = product_atom_to_py(py, &a)?;
        avg_py.set_item(&key, v)?;
        keys.push(key);
    }
    let ptw_py = match ptw_opt {
        None => None,
        Some(ptw) => {
            let d = PyDict::new(py);
            for ((si, st), atom_vals) in ptw {
                let inner = PyDict::new(py);
                for (key, (_, v)) in keys.iter().zip(atom_vals) {
                    inner.set_item(key, v)?;
                }
                let key = PyTuple::new(py, [state_to_py(py, &si)?, state_to_py(py, &st)?])?;
                d.set_item(key, inner)?;
            }
            Some(d)
        }
    };
    Ok((ptw_py, avg_py))
}

#[pyfunction]
fn generalized_information_decomposition<'py>(
    py: Python<'py>,
    post_states: Vec<Vec<i64>>,
    post_probs: Vec<f64>,
    prior_states: Vec<Vec<i64>>,
    prior_probs: Vec<f64>,
    redundancy_function: &str,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    let post = dist_from_vecs(post_states, post_probs)?;
    let prior = dist_from_vecs(prior_states, prior_probs)?;
    let (ptw, avg) =
        discrete::generalized_information_decomposition(&post, &prior, redundancy_function)
            .map_err(err_to_py)?;
    let avg_py = PyDict::new(py);
    let mut keys = Vec::with_capacity(avg.len());
    for (a, v) in avg {
        let key = atom_to_py(py, &a)?;
        avg_py.set_item(&key, v)?;
        keys.push(key);
    }
    let ptw_py = PyDict::new(py);
    for (s, atom_vals) in ptw {
        let inner = PyDict::new(py);
        for (key, (_, v)) in keys.iter().zip(atom_vals) {
            inner.set_item(key, v)?;
        }
        ptw_py.set_item(state_to_py(py, &s)?, inner)?;
    }
    Ok((ptw_py, avg_py))
}

#[pyfunction]
fn idep_partial_information_decomposition<'py>(
    py: Python<'py>,
    input_0: Vec<usize>,
    input_1: Vec<usize>,
    target: Vec<usize>,
    states: Vec<Vec<i64>>,
    probs: Vec<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let dist = dist_from_vecs(states, probs)?;
    let res = discrete::idep_partial_information_decomposition(&input_0, &input_1, &target, &dist)
        .map_err(err_to_py)?;
    idep_to_py(py, res)
}

#[pyfunction]
fn alpha_synergistic_entropy(
    states: Vec<Vec<i64>>,
    probs: Vec<f64>,
    alpha: usize,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
) -> PyResult<Vec<(Vec<i64>, f64)>> {
    let dist = dist_from_vecs(states, probs)?;
    let res = discrete::alpha_synergistic_entropy(&dist, alpha, num_samples, definition, seed)
        .map_err(err_to_py)?;
    Ok(res.into_iter().collect())
}

#[pyfunction]
fn partial_entropy_spectra(
    states: Vec<Vec<i64>>,
    probs: Vec<f64>,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
) -> PyResult<Vec<(Vec<i64>, Vec<f64>)>> {
    let dist = dist_from_vecs(states, probs)?;
    let res = discrete::partial_entropy_spectra(&dist, num_samples, definition, seed)
        .map_err(err_to_py)?;
    Ok(res.into_iter().collect())
}

#[pyfunction]
fn partial_kullback_leibler_spectra(
    post_states: Vec<Vec<i64>>,
    post_probs: Vec<f64>,
    prior_states: Vec<Vec<i64>>,
    prior_probs: Vec<f64>,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
) -> PyResult<Vec<(Vec<i64>, Vec<f64>)>> {
    let post = dist_from_vecs(post_states, post_probs)?;
    let prior = dist_from_vecs(prior_states, prior_probs)?;
    let res =
        discrete::partial_kullback_leibler_spectra(&post, &prior, num_samples, definition, seed)
            .map_err(err_to_py)?;
    Ok(res.into_iter().collect())
}

#[pyfunction]
fn partial_total_correlation_spectra(
    states: Vec<Vec<i64>>,
    probs: Vec<f64>,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
) -> PyResult<Vec<(Vec<i64>, Vec<f64>)>> {
    let dist = dist_from_vecs(states, probs)?;
    let res = discrete::partial_total_correlation_spectra(&dist, num_samples, definition, seed)
        .map_err(err_to_py)?;
    Ok(res.into_iter().collect())
}

#[pyfunction]
fn partial_information_spectra(
    inputs: Vec<usize>,
    target: Vec<usize>,
    states: Vec<Vec<i64>>,
    probs: Vec<f64>,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
) -> PyResult<Vec<f64>> {
    let dist = dist_from_vecs(states, probs)?;
    discrete::partial_information_spectra(&inputs, &target, &dist, num_samples, definition, seed)
        .map_err(err_to_py)
}

#[pyfunction]
fn lempel_ziv_complexity(seq: Vec<u64>, return_dict: bool) -> (f64, Option<Vec<Vec<u64>>>) {
    discrete::lempel_ziv_complexity(&seq, return_dict)
}

#[pyfunction]
fn lempel_ziv_mutual_information(x: Vec<u64>, y: Vec<u64>) -> f64 {
    discrete::lempel_ziv_mutual_information(&x, &y)
}

#[pyfunction]
fn conditional_lempel_ziv_complexity(x: Vec<u64>, y: Vec<u64>) -> f64 {
    discrete::conditional_lempel_ziv_complexity(&x, &y)
}

#[pyfunction]
fn lempel_ziv_total_correlation(data: PyReadonlyArray2<i64>) -> f64 {
    discrete::lempel_ziv_total_correlation(&data.as_array())
}

#[pyfunction]
fn lempel_ziv_delta_k(k: i64, data: PyReadonlyArray2<i64>) -> f64 {
    discrete::lempel_ziv_delta_k(k, &data.as_array())
}

#[pyfunction(signature = (x, y, method="lz78"))]
fn cross_lempel_ziv_complexity(x: Vec<u64>, y: Vec<u64>, method: &str) -> PyResult<f64> {
    match method {
        "lz78" => Ok(discrete::cross_lempel_ziv_complexity(&x, &y)),
        "syntropy" => Ok(discrete::syntropy_cross_lempel_ziv_complexity(&x, &y)),
        _ => Err(pyo3::exceptions::PyValueError::new_err(
            "method must be 'lz78' or 'syntropy'.",
        )),
    }
}

#[pyfunction]
fn construct_joint_distribution(data: PyReadonlyArray2<i64>) -> (Vec<Vec<i64>>, Vec<f64>) {
    dist_to_py_pairs(discrete::construct_joint_distribution(&data.as_array()))
}

#[pyfunction]
fn generate_closed_distribution(n: usize, seed: u64) -> PyResult<(Vec<Vec<i64>>, Vec<f64>)> {
    discrete::try_generate_closed_distribution(n, seed)
        .map(dist_to_py_pairs)
        .map_err(err_to_py)
}

#[pyfunction]
fn get_marginal_distribution(
    idxs: Vec<usize>,
    states: Vec<Vec<i64>>,
    probs: Vec<f64>,
) -> PyResult<(Vec<Vec<i64>>, Vec<f64>)> {
    let dist = dist_from_vecs(states, probs)?;
    check_indices(dist.n_vars, &[&idxs]).map_err(err_to_py)?;
    Ok(dist_to_py_pairs(discrete::get_marginal_distribution(
        &idxs, &dist,
    )))
}

#[pyfunction]
fn dirichlet_probabilities(
    data: PyReadonlyArray2<i64>,
    prior_name: Option<&str>,
    prior_custom: Option<Vec<f64>>,
    alphabet: Option<Vec<Vec<i64>>>,
) -> PyResult<(Vec<Vec<i64>>, Vec<f64>)> {
    let prior = if let Some(name) = prior_name {
        DirichletPrior::Named(name)
    } else if let Some(ref custom) = prior_custom {
        DirichletPrior::Custom(custom)
    } else {
        return Err(err_to_py("Must provide either prior_name or prior_custom".into()));
    };
    let d = discrete::dirichlet_probabilities(&data.as_array(), prior, alphabet.as_deref())
        .map_err(err_to_py)?;
    Ok(dist_to_py_pairs(d))
}

#[pyfunction]
fn miller_madow_entropy(data: PyReadonlyArray2<i64>) -> f64 {
    discrete::miller_madow_entropy(&data.as_array())
}

#[pyfunction]
fn grassberger_entropy(data: PyReadonlyArray2<i64>) -> f64 {
    discrete::grassberger_entropy(&data.as_array())
}

#[pyfunction]
fn chao_shen_entropy(data: PyReadonlyArray2<i64>) -> f64 {
    discrete::chao_shen_entropy(&data.as_array())
}

#[pyfunction]
fn dirichlet_entropy(
    data: PyReadonlyArray2<i64>,
    alphabet: Option<Vec<Vec<i64>>>,
    alpha: Option<f64>,
) -> PyResult<f64> {
    let h = discrete::dirichlet_entropy(&data.as_array(), alphabet.as_deref(), alpha);
    if !h.is_finite() {
        return Err(err_to_py(
            "Invalid Dirichlet concentration, observations or alphabet.".into(),
        ));
    }
    Ok(h)
}

#[pyfunction]
fn panzeri_treves_mutual_information(
    idxs_x: Vec<usize>,
    idxs_y: Vec<usize>,
    data: PyReadonlyArray2<i64>,
) -> PyResult<f64> {
    check_indices(data.as_array().nrows(), &[&idxs_x, &idxs_y]).map_err(err_to_py)?;
    Ok(discrete::panzeri_treves_mutual_information(
        &idxs_x,
        &idxs_y,
        &data.as_array(),
    ))
}

#[pyfunction]
fn local_precompute_sources<'py>(
    py: Python<'py>,
    states: Vec<Vec<i64>>,
    probs: Vec<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let dist = dist_from_vecs(states, probs)?;
    crate::core_math::check_subset_size(dist.n_vars, None).map_err(err_to_py)?;
    let src = discrete::local_precompute_sources(&dist);
    let out = PyDict::new(py);
    for (s, inner_map) in src {
        let inner = PyDict::new(py);
        for (k, v) in inner_map {
            inner.set_item(PyTuple::new(py, k.iter().copied())?, v)?;
        }
        out.set_item(state_to_py(py, &s)?, inner)?;
    }
    Ok(out)
}

#[pyfunction]
fn hsx_discrete_redundancy(
    atom: Vec<Vec<usize>>,
    state: Vec<i64>,
    states: Vec<Vec<i64>>,
    probs: Vec<f64>,
) -> PyResult<f64> {
    if atom.is_empty() || atom.iter().any(Vec::is_empty) {
        return Err(err_to_py(
            "Expected nonempty antichain of nonempty sources".into(),
        ));
    }
    let dist = dist_from_vecs(states, probs)?;
    for group in &atom {
        check_indices(dist.n_vars, &[group]).map_err(err_to_py)?;
    }
    Ok(discrete::hsx_discrete_redundancy(&atom, &state, &dist))
}

#[pyfunction]
fn _mmi_redundancy(
    left: Vec<Vec<usize>>,
    right: Vec<Vec<usize>>,
    states: Vec<Vec<i64>>,
    probs: Vec<f64>,
) -> PyResult<f64> {
    if left.is_empty()
        || right.is_empty()
        || left.iter().chain(&right).any(Vec::is_empty)
    {
        return Err(err_to_py(
            "MMI requires nonempty antichains of nonempty sources".into(),
        ));
    }
    let dist = dist_from_vecs(states, probs)?;
    for group in left.iter().chain(&right) {
        check_indices(dist.n_vars, &[group]).map_err(err_to_py)?;
    }
    let mut minimum = f64::INFINITY;
    for x in &left {
        for y in &right {
            minimum = minimum.min(discrete::mean_mi(x, y, &dist));
        }
    }
    Ok(minimum)
}

#[pyfunction]
fn _information_redundancy(
    left: Vec<Vec<usize>>,
    right: Vec<Vec<usize>>,
    state: Vec<i64>,
    states: Vec<Vec<i64>>,
    probs: Vec<f64>,
    isx: bool,
) -> PyResult<f64> {
    let dist = dist_from_vecs(states, probs)?;
    if left.is_empty() || right.is_empty() || left.iter().chain(&right).any(Vec::is_empty) {
        return Err(err_to_py(
            "Expected nonempty antichains of nonempty sources".to_owned(),
        ));
    }
    for group in left.iter().chain(&right) {
        check_indices(dist.n_vars, &[group]).map_err(err_to_py)?;
    }
    Ok(discrete::information_redundancy(
        left, right, &state, &dist, isx,
    ))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let _ = PyList::empty(m.py());
    m.add_function(wrap_pyfunction!(shannon_entropy, m)?)?;
    m.add_function(wrap_pyfunction!(conditional_entropy, m)?)?;
    m.add_function(wrap_pyfunction!(mutual_information, m)?)?;
    m.add_function(wrap_pyfunction!(conditional_mutual_information, m)?)?;
    m.add_function(wrap_pyfunction!(kullback_leibler_divergence, m)?)?;
    m.add_function(wrap_pyfunction!(total_correlation, m)?)?;
    m.add_function(wrap_pyfunction!(delta_k, m)?)?;
    m.add_function(wrap_pyfunction!(s_information, m)?)?;
    m.add_function(wrap_pyfunction!(dual_total_correlation, m)?)?;
    m.add_function(wrap_pyfunction!(o_information, m)?)?;
    m.add_function(wrap_pyfunction!(description_complexity, m)?)?;
    m.add_function(wrap_pyfunction!(co_information, m)?)?;
    m.add_function(wrap_pyfunction!(tse_complexity, m)?)?;
    m.add_function(wrap_pyfunction!(constrained_maximum_entropy_distributions, m)?)?;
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
    m.add_function(wrap_pyfunction!(lempel_ziv_complexity, m)?)?;
    m.add_function(wrap_pyfunction!(lempel_ziv_mutual_information, m)?)?;
    m.add_function(wrap_pyfunction!(conditional_lempel_ziv_complexity, m)?)?;
    m.add_function(wrap_pyfunction!(lempel_ziv_total_correlation, m)?)?;
    m.add_function(wrap_pyfunction!(lempel_ziv_delta_k, m)?)?;
    m.add_function(wrap_pyfunction!(cross_lempel_ziv_complexity, m)?)?;
    m.add_function(wrap_pyfunction!(construct_joint_distribution, m)?)?;
    m.add_function(wrap_pyfunction!(generate_closed_distribution, m)?)?;
    m.add_function(wrap_pyfunction!(get_marginal_distribution, m)?)?;
    m.add_function(wrap_pyfunction!(dirichlet_probabilities, m)?)?;
    m.add_function(wrap_pyfunction!(miller_madow_entropy, m)?)?;
    m.add_function(wrap_pyfunction!(grassberger_entropy, m)?)?;
    m.add_function(wrap_pyfunction!(chao_shen_entropy, m)?)?;
    m.add_function(wrap_pyfunction!(dirichlet_entropy, m)?)?;
    m.add_function(wrap_pyfunction!(panzeri_treves_mutual_information, m)?)?;
    m.add_function(wrap_pyfunction!(local_precompute_sources, m)?)?;
    m.add_function(wrap_pyfunction!(hsx_discrete_redundancy, m)?)?;
    m.add_function(wrap_pyfunction!(_information_redundancy, m)?)?;
    m.add_function(wrap_pyfunction!(_mmi_redundancy, m)?)?;
    Ok(())
}
