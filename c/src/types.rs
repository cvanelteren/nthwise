//! Opaque handles and POD C structs exposed across the C99 ABI.

use crate::{
    copy_array2_rowmajor, copy_array3_rowmajor, copy_to_out, cstr_to_str, err_arg, err_comp,
    err_null, ffi_try, nthwise_status_t, slice_from_ptr,
};
use ndarray::{Array2, Array3};
use nthwise::discrete::{DiscreteDist, IDepResult};
use nthwise::epid::{AcibResult, EpidNetworkResult, EpidPairResult};
use nthwise::impact::{DecayFit, InformationImpactResult, PartitionedImpactResult};
use nthwise::lattices::{Atom, Lattice, ProductAtom};
use nthwise::neural::{FlowConfig, HigherOrderResult, NormalizingFlow, TrainConfig};
use num_complex::Complex64;
use std::ffi::c_char;

// =========================================================================
// POD C structs
// =========================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct nthwise_idep_result_t {
    pub unq0: f64,
    pub unq1: f64,
    pub red: f64,
    pub syn: f64,
}

impl From<IDepResult> for nthwise_idep_result_t {
    fn from(r: IDepResult) -> Self {
        Self {
            unq0: r.unq0,
            unq1: r.unq1,
            red: r.red,
            syn: r.syn,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct nthwise_amalgamated_pid_t {
    pub unique_source: f64,
    pub unique_remainder: f64,
    pub redundant: f64,
    pub synergistic: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct nthwise_flow_config_t {
    pub num_layers: usize,
    pub hidden_features: usize,
    pub dropout_probability: f64,
    pub seed: u64,
}

impl From<nthwise_flow_config_t> for FlowConfig {
    fn from(c: nthwise_flow_config_t) -> Self {
        Self {
            num_layers: c.num_layers,
            hidden_features: c.hidden_features,
            dropout_probability: c.dropout_probability,
            seed: c.seed,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct nthwise_train_config_t {
    pub batch_size: usize,
    pub lr: f64,
    pub num_epochs: usize,
    pub weight_decay: f64,
    pub convergence_threshold: f64,
    pub alpha: f64,
    pub verbose: bool,
    pub seed: u64,
}

impl From<nthwise_train_config_t> for TrainConfig {
    fn from(c: nthwise_train_config_t) -> Self {
        Self {
            batch_size: c.batch_size,
            lr: c.lr,
            num_epochs: c.num_epochs,
            weight_decay: c.weight_decay,
            convergence_threshold: c.convergence_threshold,
            alpha: c.alpha,
            verbose: c.verbose,
            seed: c.seed,
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nthwise_flow_config_default() -> nthwise_flow_config_t {
    let d = FlowConfig::default();
    nthwise_flow_config_t {
        num_layers: d.num_layers,
        hidden_features: d.hidden_features,
        dropout_probability: d.dropout_probability,
        seed: d.seed,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nthwise_train_config_default() -> nthwise_train_config_t {
    let d = TrainConfig::default();
    nthwise_train_config_t {
        batch_size: d.batch_size,
        lr: d.lr,
        num_epochs: d.num_epochs,
        weight_decay: d.weight_decay,
        convergence_threshold: d.convergence_threshold,
        alpha: d.alpha,
        verbose: d.verbose,
        seed: d.seed,
    }
}

// =========================================================================
// Helper: canonical formatting of single / product antichain atoms
// =========================================================================

pub(crate) fn format_atom(atom: &Atom) -> String {
    let mut s = String::from("(");
    for (i, src) in atom.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push('(');
        for (j, v) in src.iter().enumerate() {
            if j > 0 {
                s.push_str(", ");
            }
            s.push_str(&v.to_string());
        }
        if src.len() == 1 {
            s.push(',');
        }
        s.push(')');
    }
    if atom.len() == 1 {
        s.push(',');
    }
    s.push(')');
    s
}

pub(crate) fn format_product_atom(patom: &ProductAtom) -> String {
    format!("({}, {})", format_atom(&patom.0), format_atom(&patom.1))
}

pub(crate) unsafe fn write_cstr_buf(
    src: &str,
    buf: *mut c_char,
    buf_len: usize,
) -> usize {
    let bytes = src.as_bytes();
    let needed = bytes.len();
    if !buf.is_null() && buf_len > 0 {
        let to_copy = needed.min(buf_len - 1);
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf as *mut u8, to_copy);
            *buf.add(to_copy) = 0;
        }
    }
    needed
}

// =========================================================================
// Opaque handle: nthwise_discrete_dist_t
// =========================================================================

pub struct nthwise_discrete_dist_t {
    pub(crate) inner: DiscreteDist,
}

// =========================================================================
// Opaque handle: nthwise_lattice_t
// =========================================================================

pub(crate) enum LatticeKind {
    Single(Lattice<Atom>),
    Product(Lattice<ProductAtom>),
}

pub struct nthwise_lattice_t {
    pub(crate) kind: LatticeKind,
}

// =========================================================================
// Opaque handle: nthwise_decomp_result_t
// =========================================================================

pub(crate) enum DecompAtoms {
    Single(Vec<Atom>),
    Product(Vec<ProductAtom>),
}

pub(crate) enum DecompLocal {
    None,
    /// Continuous per-atom local vectors (each length `n_samples`).
    Continuous {
        n_samples: usize,
        values: Vec<Vec<f64>>,
    },
    /// Discrete per-state local values: `states` (n_states x state_width),
    /// `values` (n_states x n_atoms, flattened per state).
    Discrete {
        state_width: usize,
        states: Vec<Vec<i64>>,
        values: Vec<Vec<f64>>,
    },
}

pub struct nthwise_decomp_result_t {
    pub(crate) atoms: DecompAtoms,
    pub(crate) avg: Vec<f64>,
    pub(crate) local: DecompLocal,
}

impl nthwise_decomp_result_t {
    pub(crate) fn from_single_avg(avg_pairs: Vec<(Atom, f64)>) -> Self {
        let (atoms, avg): (Vec<_>, Vec<_>) = avg_pairs.into_iter().unzip();
        Self {
            atoms: DecompAtoms::Single(atoms),
            avg,
            local: DecompLocal::None,
        }
    }

    pub(crate) fn from_product_avg(avg_pairs: Vec<(ProductAtom, f64)>) -> Self {
        let (atoms, avg): (Vec<_>, Vec<_>) = avg_pairs.into_iter().unzip();
        Self {
            atoms: DecompAtoms::Product(atoms),
            avg,
            local: DecompLocal::None,
        }
    }

    pub(crate) fn from_single_continuous(
        ptw_pairs: Vec<(Atom, Array2<f64>)>,
        avg_pairs: Vec<(Atom, f64)>,
    ) -> Self {
        let (atoms, avg): (Vec<_>, Vec<_>) = avg_pairs.into_iter().unzip();
        let n_samples = ptw_pairs.first().map(|(_, a)| a.len()).unwrap_or(0);
        let mut ptw_map: std::collections::HashMap<Atom, Vec<f64>> = ptw_pairs
            .into_iter()
            .map(|(a, arr)| (a, arr.iter().copied().collect()))
            .collect();
        let values = atoms
            .iter()
            .map(|a| ptw_map.remove(a).unwrap_or_else(|| vec![0.0; n_samples]))
            .collect();
        Self {
            atoms: DecompAtoms::Single(atoms),
            avg,
            local: DecompLocal::Continuous { n_samples, values },
        }
    }

    pub(crate) fn from_product_continuous(
        ptw_pairs: Vec<(ProductAtom, Array2<f64>)>,
        avg_pairs: Vec<(ProductAtom, f64)>,
    ) -> Self {
        let (atoms, avg): (Vec<_>, Vec<_>) = avg_pairs.into_iter().unzip();
        let n_samples = ptw_pairs.first().map(|(_, a)| a.len()).unwrap_or(0);
        let mut ptw_map: std::collections::HashMap<ProductAtom, Vec<f64>> = ptw_pairs
            .into_iter()
            .map(|(a, arr)| (a, arr.iter().copied().collect()))
            .collect();
        let values = atoms
            .iter()
            .map(|a| ptw_map.remove(a).unwrap_or_else(|| vec![0.0; n_samples]))
            .collect();
        Self {
            atoms: DecompAtoms::Product(atoms),
            avg,
            local: DecompLocal::Continuous { n_samples, values },
        }
    }

    pub(crate) fn from_single_discrete(
        ptw_opt: Option<Vec<(Vec<i64>, Vec<(Atom, f64)>)>>,
        avg_pairs: Vec<(Atom, f64)>,
    ) -> Self {
        let (atoms, avg): (Vec<_>, Vec<_>) = avg_pairs.into_iter().unzip();
        let local = match ptw_opt {
            None => DecompLocal::None,
            Some(ptw_list) => {
                let state_width = ptw_list.first().map(|(s, _)| s.len()).unwrap_or(0);
                let mut states = Vec::with_capacity(ptw_list.len());
                let mut values = Vec::with_capacity(ptw_list.len());
                for (st, av) in ptw_list {
                    let map: std::collections::HashMap<Atom, f64> = av.into_iter().collect();
                    let row: Vec<f64> = atoms
                        .iter()
                        .map(|a| map.get(a).copied().unwrap_or(0.0))
                        .collect();
                    states.push(st);
                    values.push(row);
                }
                DecompLocal::Discrete {
                    state_width,
                    states,
                    values,
                }
            }
        };
        Self {
            atoms: DecompAtoms::Single(atoms),
            avg,
            local,
        }
    }

    pub(crate) fn from_product_discrete(
        ptw_opt: Option<Vec<(Vec<i64>, Vec<(ProductAtom, f64)>)>>,
        avg_pairs: Vec<(ProductAtom, f64)>,
    ) -> Self {
        let (atoms, avg): (Vec<_>, Vec<_>) = avg_pairs.into_iter().unzip();
        let local = match ptw_opt {
            None => DecompLocal::None,
            Some(ptw_list) => {
                let state_width = ptw_list.first().map(|(s, _)| s.len()).unwrap_or(0);
                let mut states = Vec::with_capacity(ptw_list.len());
                let mut values = Vec::with_capacity(ptw_list.len());
                for (st, av) in ptw_list {
                    let map: std::collections::HashMap<ProductAtom, f64> = av.into_iter().collect();
                    let row: Vec<f64> = atoms
                        .iter()
                        .map(|a| map.get(a).copied().unwrap_or(0.0))
                        .collect();
                    states.push(st);
                    values.push(row);
                }
                DecompLocal::Discrete {
                    state_width,
                    states,
                    values,
                }
            }
        };
        Self {
            atoms: DecompAtoms::Product(atoms),
            avg,
            local,
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_decomp_free(res: *mut nthwise_decomp_result_t) {
    if !res.is_null() {
        unsafe { drop(Box::from_raw(res)) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_decomp_n_atoms(res: *const nthwise_decomp_result_t) -> usize {
    if res.is_null() {
        return 0;
    }
    unsafe { (*res).avg.len() }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_decomp_is_product(res: *const nthwise_decomp_result_t) -> bool {
    if res.is_null() {
        return false;
    }
    matches!(unsafe { &(*res).atoms }, DecompAtoms::Product(_))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_decomp_has_local(res: *const nthwise_decomp_result_t) -> bool {
    if res.is_null() {
        return false;
    }
    !matches!(unsafe { &(*res).local }, DecompLocal::None)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_decomp_is_local_discrete(
    res: *const nthwise_decomp_result_t,
) -> bool {
    if res.is_null() {
        return false;
    }
    matches!(unsafe { &(*res).local }, DecompLocal::Discrete { .. })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_decomp_n_local_samples(
    res: *const nthwise_decomp_result_t,
) -> usize {
    if res.is_null() {
        return 0;
    }
    match unsafe { &(*res).local } {
        DecompLocal::Continuous { n_samples, .. } => *n_samples,
        DecompLocal::Discrete { states, .. } => states.len(),
        DecompLocal::None => 0,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_decomp_local_state_width(
    res: *const nthwise_decomp_result_t,
) -> usize {
    if res.is_null() {
        return 0;
    }
    match unsafe { &(*res).local } {
        DecompLocal::Discrete { state_width, .. } => *state_width,
        _ => 0,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_decomp_atom_avg(
    res: *const nthwise_decomp_result_t,
    atom_idx: usize,
) -> f64 {
    if res.is_null() {
        return f64::NAN;
    }
    let r = unsafe { &*res };
    r.avg.get(atom_idx).copied().unwrap_or(f64::NAN)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_decomp_copy_avg(
    res: *const nthwise_decomp_result_t,
    out_avg: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if res.is_null() {
            return Err(err_null("res"));
        }
        unsafe { copy_to_out(out_avg, &(*res).avg, "out_avg") }
    })
}

/// Write the canonical atom label (e.g. `((0,), (1,))`) into `buf` (NUL-terminated).
/// Returns the full byte length excluding the NUL terminator (so calling with
/// `buf = NULL, buf_len = 0` queries the required buffer size).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_decomp_atom_label(
    res: *const nthwise_decomp_result_t,
    atom_idx: usize,
    buf: *mut c_char,
    buf_len: usize,
) -> usize {
    if res.is_null() {
        return 0;
    }
    let label = match unsafe { &(*res).atoms } {
        DecompAtoms::Single(atoms) => match atoms.get(atom_idx) {
            Some(a) => format_atom(a),
            None => return 0,
        },
        DecompAtoms::Product(patoms) => match patoms.get(atom_idx) {
            Some(pa) => format_product_atom(pa),
            None => return 0,
        },
    };
    unsafe { write_cstr_buf(&label, buf, buf_len) }
}

/// Return number of sources in an atom (for product atoms, `side = 0` is left/past, `side = 1` is right/future).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_decomp_atom_n_sources(
    res: *const nthwise_decomp_result_t,
    atom_idx: usize,
    side: usize,
) -> usize {
    if res.is_null() {
        return 0;
    }
    match unsafe { &(*res).atoms } {
        DecompAtoms::Single(atoms) => {
            if side != 0 {
                return 0;
            }
            atoms.get(atom_idx).map_or(0, Vec::len)
        }
        DecompAtoms::Product(patoms) => patoms.get(atom_idx).map_or(0, |(l, r)| {
            if side == 0 {
                l.len()
            } else if side == 1 {
                r.len()
            } else {
                0
            }
        }),
    }
}

/// Return the number of variables in source `src_idx` of `atom_idx` (`side`: 0 for single or product-left, 1 for product-right).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_decomp_atom_source_len(
    res: *const nthwise_decomp_result_t,
    atom_idx: usize,
    side: usize,
    src_idx: usize,
) -> usize {
    if res.is_null() {
        return 0;
    }
    let atom = match unsafe { &(*res).atoms } {
        DecompAtoms::Single(atoms) if side == 0 => atoms.get(atom_idx),
        DecompAtoms::Product(patoms) => patoms.get(atom_idx).and_then(|(l, r)| match side {
            0 => Some(l),
            1 => Some(r),
            _ => None,
        }),
        _ => None,
    };
    atom.and_then(|a| a.get(src_idx)).map_or(0, Vec::len)
}

/// Copy variable indices of source `src_idx` of `atom_idx` into `out_vars`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_decomp_atom_source_copy(
    res: *const nthwise_decomp_result_t,
    atom_idx: usize,
    side: usize,
    src_idx: usize,
    out_vars: *mut usize,
) -> nthwise_status_t {
    ffi_try(|| {
        if res.is_null() {
            return Err(err_null("res"));
        }
        let atom = match unsafe { &(*res).atoms } {
            DecompAtoms::Single(atoms) if side == 0 => atoms.get(atom_idx),
            DecompAtoms::Product(patoms) => patoms.get(atom_idx).and_then(|(l, r)| match side {
                0 => Some(l),
                1 => Some(r),
                _ => None,
            }),
            _ => None,
        }
        .ok_or_else(|| err_arg("atom_idx or side out of range"))?;
        let src = atom
            .get(src_idx)
            .ok_or_else(|| err_arg("src_idx out of range"))?;
        unsafe { copy_to_out(out_vars, src, "out_vars") }
    })
}

/// Copy continuous local values for `atom_idx` (length `n_local_samples`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_decomp_copy_local_continuous(
    res: *const nthwise_decomp_result_t,
    atom_idx: usize,
    out_values: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if res.is_null() {
            return Err(err_null("res"));
        }
        match unsafe { &(*res).local } {
            DecompLocal::Continuous { values, .. } => {
                let row = values
                    .get(atom_idx)
                    .ok_or_else(|| err_arg("atom_idx out of range"))?;
                unsafe { copy_to_out(out_values, row, "out_values") }
            }
            _ => Err(err_arg("Decomposition does not contain continuous local values")),
        }
    })
}

/// Copy discrete local states (`n_local_samples * state_width` row-major i64) and
/// values (`n_local_samples * n_atoms` row-major f64). Either pointer may be NULL to skip.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_decomp_copy_local_discrete(
    res: *const nthwise_decomp_result_t,
    out_states: *mut i64,
    out_values: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if res.is_null() {
            return Err(err_null("res"));
        }
        match unsafe { &(*res).local } {
            DecompLocal::Discrete {
                state_width,
                states,
                values,
            } => {
                if !out_states.is_null() {
                    let mut flat_s = Vec::with_capacity(states.len() * *state_width);
                    for st in states {
                        flat_s.extend_from_slice(st);
                    }
                    unsafe { copy_to_out(out_states, &flat_s, "out_states")? };
                }
                if !out_values.is_null() {
                    let n_atoms = unsafe { (*res).avg.len() };
                    let mut flat_v = Vec::with_capacity(values.len() * n_atoms);
                    for row in values {
                        flat_v.extend_from_slice(row);
                    }
                    unsafe { copy_to_out(out_values, &flat_v, "out_values")? };
                }
                Ok(())
            }
            _ => Err(err_arg("Decomposition does not contain discrete local values")),
        }
    })
}

/// Parse a single-target antichain atom label formatted like `"((0,), (1,))"` or `"((0, 1),)"`.
pub(crate) fn parse_single_atom_label(label: &str) -> Result<Atom, (nthwise_status_t, String)> {
    let s = label.trim();
    if !s.starts_with('(') || !s.ends_with(')') {
        return Err(err_arg(format!("Invalid atom label: {label}")));
    }
    let inner = &s[1..s.len() - 1];
    let mut atom: Atom = Vec::new();
    let bytes = inner.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if bytes[i] != b'(' {
            return Err(err_arg(format!("Invalid atom label: {label}")));
        }
        i += 1;
        let start = i;
        let mut depth = 1usize;
        while i < bytes.len() && depth > 0 {
            if bytes[i] == b'(' {
                return Err(err_arg(format!(
                    "Expected single-target atom label, not nested product atom: {label}"
                )));
            } else if bytes[i] == b')' {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
            i += 1;
        }
        if depth != 0 {
            return Err(err_arg(format!("Unclosed group in atom label: {label}")));
        }
        let group_str = &inner[start..i];
        i += 1; // skip ')'
        let mut src = Vec::new();
        for tok in group_str.split(',') {
            let t = tok.trim();
            if t.is_empty() {
                continue;
            }
            let idx = t
                .parse::<usize>()
                .map_err(|_| err_arg(format!("Invalid index '{t}' in atom label: {label}")))?;
            src.push(idx);
        }
        if src.is_empty() {
            return Err(err_arg(format!("Empty source group in atom label: {label}")));
        }
        atom.push(src);
    }
    if atom.is_empty() {
        return Err(err_arg(format!("Empty atom label: {label}")));
    }
    Ok(atom)
}

/// Compute representational complexity of a single-target decomposition result.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_decomp_representational_complexity(
    res: *const nthwise_decomp_result_t,
    use_max: bool,
    out_val: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if res.is_null() {
            return Err(err_null("res"));
        }
        if out_val.is_null() {
            return Err(err_null("out_val"));
        }
        let pairs: Vec<(Atom, f64)> = match unsafe { &(*res).atoms } {
            DecompAtoms::Single(atoms) => atoms
                .iter()
                .cloned()
                .zip(unsafe { (*res).avg.iter().copied() })
                .collect(),
            DecompAtoms::Product(_) => {
                return Err(err_arg(
                    "representational_complexity applies to single-target decompositions only",
                ));
            }
        };
        let v = nthwise::discrete::representational_complexity(&pairs, use_max);
        if !v.is_finite() {
            return Err(err_comp(
                "representational_complexity produced a non-finite value",
            ));
        }
        unsafe { *out_val = v };
        Ok(())
    })
}

/// Compute representational complexity from formatted atom labels and scalar values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_representational_complexity_from_labels(
    atom_labels: *const *const c_char,
    values: *const f64,
    n_atoms: usize,
    use_max: bool,
    out_val: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if out_val.is_null() {
            return Err(err_null("out_val"));
        }
        let labels = unsafe { slice_from_ptr(atom_labels, n_atoms, "atom_labels")? };
        let vals = unsafe { slice_from_ptr(values, n_atoms, "values")? };
        let mut pairs = Vec::with_capacity(n_atoms);
        for (&lbl_ptr, &v) in labels.iter().zip(vals.iter()) {
            let lbl = unsafe { cstr_to_str(lbl_ptr, "atom_labels[i]")? };
            let atom = parse_single_atom_label(lbl)?;
            pairs.push((atom, v));
        }
        let v = nthwise::discrete::representational_complexity(&pairs, use_max);
        if !v.is_finite() {
            return Err(err_comp(
                "representational_complexity produced a non-finite value",
            ));
        }
        unsafe { *out_val = v };
        Ok(())
    })
}

// =========================================================================
// Opaque handle: nthwise_flow_t
// =========================================================================

pub struct nthwise_flow_t {
    pub(crate) inner: NormalizingFlow,
}

// =========================================================================
// Opaque handle: nthwise_higher_order_result_t (for neural::higher_order_information)
// =========================================================================

pub struct nthwise_higher_order_result_t {
    pub(crate) inner: HigherOrderResult,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_higher_order_free(res: *mut nthwise_higher_order_result_t) {
    if !res.is_null() {
        unsafe { drop(Box::from_raw(res)) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_higher_order_n_samples(
    res: *const nthwise_higher_order_result_t,
) -> usize {
    if res.is_null() {
        return 0;
    }
    unsafe { (*res).inner.tc_ptw.len() }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_higher_order_get_avgs(
    res: *const nthwise_higher_order_result_t,
    out_tc: *mut f64,
    out_dtc: *mut f64,
    out_sinfo: *mut f64,
    out_oinfo: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if res.is_null() {
            return Err(err_null("res"));
        }
        let r = unsafe { &(*res).inner };
        if !out_tc.is_null() {
            unsafe { *out_tc = r.tc_avg };
        }
        if !out_dtc.is_null() {
            unsafe { *out_dtc = r.dtc_avg };
        }
        if !out_sinfo.is_null() {
            unsafe { *out_sinfo = r.sinfo_avg };
        }
        if !out_oinfo.is_null() {
            unsafe { *out_oinfo = r.oinfo_avg };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_higher_order_copy_ptw(
    res: *const nthwise_higher_order_result_t,
    out_tc: *mut f64,
    out_dtc: *mut f64,
    out_sinfo: *mut f64,
    out_oinfo: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if res.is_null() {
            return Err(err_null("res"));
        }
        let r = unsafe { &(*res).inner };
        if !out_tc.is_null() {
            unsafe { copy_to_out(out_tc, r.tc_ptw.as_slice().unwrap(), "out_tc")? };
        }
        if !out_dtc.is_null() {
            unsafe { copy_to_out(out_dtc, r.dtc_ptw.as_slice().unwrap(), "out_dtc")? };
        }
        if !out_sinfo.is_null() {
            unsafe { copy_to_out(out_sinfo, r.sinfo_ptw.as_slice().unwrap(), "out_sinfo")? };
        }
        if !out_oinfo.is_null() {
            unsafe { copy_to_out(out_oinfo, r.oinfo_ptw.as_slice().unwrap(), "out_oinfo")? };
        }
        Ok(())
    })
}

// =========================================================================
// Opaque handle: nthwise_sa_result_t (simulated annealing)
// =========================================================================

pub struct nthwise_sa_result_t {
    pub(crate) best_set: Vec<usize>,
    pub(crate) best_val: f64,
    pub(crate) trace: Vec<f64>,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_sa_result_free(res: *mut nthwise_sa_result_t) {
    if !res.is_null() {
        unsafe { drop(Box::from_raw(res)) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_sa_result_best_val(res: *const nthwise_sa_result_t) -> f64 {
    if res.is_null() {
        return f64::NAN;
    }
    unsafe { (*res).best_val }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_sa_result_set_len(res: *const nthwise_sa_result_t) -> usize {
    if res.is_null() {
        return 0;
    }
    unsafe { (*res).best_set.len() }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_sa_result_trace_len(res: *const nthwise_sa_result_t) -> usize {
    if res.is_null() {
        return 0;
    }
    unsafe { (*res).trace.len() }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_sa_result_copy(
    res: *const nthwise_sa_result_t,
    out_best_set: *mut usize,
    out_trace: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if res.is_null() {
            return Err(err_null("res"));
        }
        if !out_best_set.is_null() {
            unsafe { copy_to_out(out_best_set, &(*res).best_set, "out_best_set")? };
        }
        if !out_trace.is_null() {
            unsafe { copy_to_out(out_trace, &(*res).trace, "out_trace")? };
        }
        Ok(())
    })
}

// =========================================================================
// Opaque handle: nthwise_csd_result_t (Welch cross-spectral density tensor)
// =========================================================================

pub struct nthwise_csd_result_t {
    pub(crate) tensor: Array3<Complex64>,
    pub(crate) omega: Vec<f64>,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_csd_result_free(res: *mut nthwise_csd_result_t) {
    if !res.is_null() {
        unsafe { drop(Box::from_raw(res)) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_csd_result_dims(
    res: *const nthwise_csd_result_t,
    out_n_vars: *mut usize,
    out_n_freqs: *mut usize,
) -> nthwise_status_t {
    ffi_try(|| {
        if res.is_null() {
            return Err(err_null("res"));
        }
        let (d, _, nf) = unsafe { (*res).tensor.dim() };
        if !out_n_vars.is_null() {
            unsafe { *out_n_vars = d };
        }
        if !out_n_freqs.is_null() {
            unsafe { *out_n_freqs = nf };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_csd_result_copy(
    res: *const nthwise_csd_result_t,
    out_real: *mut f64,
    out_imag: *mut f64,
    out_omega: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if res.is_null() {
            return Err(err_null("res"));
        }
        let r = unsafe { &*res };
        if !out_real.is_null() {
            let re: Vec<f64> = r.tensor.iter().map(|c| c.re).collect();
            unsafe { copy_to_out(out_real, &re, "out_real")? };
        }
        if !out_imag.is_null() {
            let im: Vec<f64> = r.tensor.iter().map(|c| c.im).collect();
            unsafe { copy_to_out(out_imag, &im, "out_imag")? };
        }
        if !out_omega.is_null() {
            unsafe { copy_to_out(out_omega, &r.omega, "out_omega")? };
        }
        Ok(())
    })
}

// =========================================================================
// Opaque handle: nthwise_decay_fit_t, nthwise_impact_result_t,
//                nthwise_partitioned_impact_result_t, nthwise_causal_impact_result_t
// =========================================================================

pub struct nthwise_decay_fit_t {
    pub(crate) inner: DecayFit,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_decay_fit_free(fit: *mut nthwise_decay_fit_t) {
    if !fit.is_null() {
        unsafe { drop(Box::from_raw(fit)) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_decay_fit_impact(fit: *const nthwise_decay_fit_t) -> f64 {
    if fit.is_null() {
        return f64::NAN;
    }
    unsafe { (*fit).inner.impact }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_decay_fit_asymptotic(fit: *const nthwise_decay_fit_t) -> f64 {
    if fit.is_null() {
        return f64::NAN;
    }
    unsafe { (*fit).inner.asymptotic }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_decay_fit_mse(fit: *const nthwise_decay_fit_t) -> f64 {
    if fit.is_null() {
        return f64::NAN;
    }
    unsafe { (*fit).inner.mse }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_decay_fit_n_params(fit: *const nthwise_decay_fit_t) -> usize {
    if fit.is_null() {
        return 0;
    }
    unsafe { (*fit).inner.params.len() }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_decay_fit_n_lags(fit: *const nthwise_decay_fit_t) -> usize {
    if fit.is_null() {
        return 0;
    }
    unsafe { (*fit).inner.fitted.len() }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_decay_fit_copy(
    fit: *const nthwise_decay_fit_t,
    out_params: *mut f64,
    out_fitted: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if fit.is_null() {
            return Err(err_null("fit"));
        }
        let f = unsafe { &(*fit).inner };
        if !out_params.is_null() {
            unsafe { copy_to_out(out_params, &f.params, "out_params")? };
        }
        if !out_fitted.is_null() {
            unsafe { copy_to_out(out_fitted, &f.fitted, "out_fitted")? };
        }
        Ok(())
    })
}

pub struct nthwise_impact_result_t {
    pub(crate) inner: InformationImpactResult,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_result_free(res: *mut nthwise_impact_result_t) {
    if !res.is_null() {
        unsafe { drop(Box::from_raw(res)) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_result_n_nodes(res: *const nthwise_impact_result_t) -> usize {
    if res.is_null() {
        return 0;
    }
    unsafe { (*res).inner.impact.len() }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_result_n_lags(res: *const nthwise_impact_result_t) -> usize {
    if res.is_null() {
        return 0;
    }
    unsafe { (*res).inner.lags.len() }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_result_n_params(
    res: *const nthwise_impact_result_t,
    node_idx: usize,
) -> usize {
    if res.is_null() {
        return 0;
    }
    let r = unsafe { &*res };
    r.inner.params.get(node_idx).map_or(0, Vec::len)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_result_copy(
    res: *const nthwise_impact_result_t,
    out_impact: *mut f64,
    out_asymptotic: *mut f64,
    out_roles: *mut f64,
    out_mi_curves: *mut f64,
    out_fitted_curves: *mut f64,
    out_mse: *mut f64,
    out_lags: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if res.is_null() {
            return Err(err_null("res"));
        }
        let r = unsafe { &(*res).inner };
        if !out_impact.is_null() {
            unsafe { copy_to_out(out_impact, &r.impact, "out_impact")? };
        }
        if !out_asymptotic.is_null() {
            unsafe { copy_to_out(out_asymptotic, &r.asymptotic, "out_asymptotic")? };
        }
        if !out_roles.is_null() {
            unsafe { copy_to_out(out_roles, &r.roles, "out_roles")? };
        }
        if !out_mi_curves.is_null() {
            unsafe { copy_array2_rowmajor(out_mi_curves, &r.mi_curves, "out_mi_curves")? };
        }
        if !out_fitted_curves.is_null() {
            unsafe {
                copy_array2_rowmajor(out_fitted_curves, &r.fitted_curves, "out_fitted_curves")?;
            }
        }
        if !out_mse.is_null() {
            unsafe { copy_to_out(out_mse, &r.mse, "out_mse")? };
        }
        if !out_lags.is_null() {
            unsafe { copy_to_out(out_lags, &r.lags, "out_lags")? };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_impact_result_copy_params(
    res: *const nthwise_impact_result_t,
    node_idx: usize,
    out_params: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if res.is_null() {
            return Err(err_null("res"));
        }
        let r = unsafe { &*res };
        let p = r.inner.params.get(node_idx)
            .ok_or_else(|| err_arg("node_idx out of range"))?;
        unsafe { copy_to_out(out_params, p, "out_params") }
    })
}

pub struct nthwise_partitioned_impact_result_t {
    pub(crate) inner: PartitionedImpactResult,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_partitioned_impact_result_free(
    res: *mut nthwise_partitioned_impact_result_t,
) {
    if !res.is_null() {
        unsafe { drop(Box::from_raw(res)) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_partitioned_impact_result_dims(
    res: *const nthwise_partitioned_impact_result_t,
    out_n_partitions: *mut usize,
    out_n_nodes: *mut usize,
    out_n_lags: *mut usize,
) -> nthwise_status_t {
    ffi_try(|| {
        if res.is_null() {
            return Err(err_null("res"));
        }
        let (np, nn, nl) = unsafe { (*res).inner.mi_curves.dim() };
        if !out_n_partitions.is_null() {
            unsafe { *out_n_partitions = np };
        }
        if !out_n_nodes.is_null() {
            unsafe { *out_n_nodes = nn };
        }
        if !out_n_lags.is_null() {
            unsafe { *out_n_lags = nl };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_partitioned_impact_result_copy(
    res: *const nthwise_partitioned_impact_result_t,
    out_partitions: *mut i64,
    out_impact: *mut f64,
    out_asymptotic: *mut f64,
    out_roles: *mut f64,
    out_mi_curves: *mut f64,
    out_fitted_curves: *mut f64,
    out_mse: *mut f64,
    out_lags: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if res.is_null() {
            return Err(err_null("res"));
        }
        let r = unsafe { &(*res).inner };
        if !out_partitions.is_null() {
            unsafe { copy_to_out(out_partitions, &r.partitions, "out_partitions")? };
        }
        if !out_impact.is_null() {
            unsafe { copy_array2_rowmajor(out_impact, &r.impact, "out_impact")? };
        }
        if !out_asymptotic.is_null() {
            unsafe { copy_array2_rowmajor(out_asymptotic, &r.asymptotic, "out_asymptotic")? };
        }
        if !out_roles.is_null() {
            unsafe { copy_to_out(out_roles, &r.roles, "out_roles")? };
        }
        if !out_mi_curves.is_null() {
            unsafe { copy_array3_rowmajor(out_mi_curves, &r.mi_curves, "out_mi_curves")? };
        }
        if !out_fitted_curves.is_null() {
            unsafe {
                copy_array3_rowmajor(out_fitted_curves, &r.fitted_curves, "out_fitted_curves")?;
            }
        }
        if !out_mse.is_null() {
            unsafe { copy_array2_rowmajor(out_mse, &r.mse, "out_mse")? };
        }
        if !out_lags.is_null() {
            unsafe { copy_to_out(out_lags, &r.lags, "out_lags")? };
        }
        Ok(())
    })
}

pub struct nthwise_causal_impact_result_t {
    pub(crate) fit: DecayFit,
    pub(crate) kl_per_node: Array2<f64>,
    pub(crate) kl_total: Vec<f64>,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_causal_impact_result_free(
    res: *mut nthwise_causal_impact_result_t,
) {
    if !res.is_null() {
        unsafe { drop(Box::from_raw(res)) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_causal_impact_result_info(
    res: *const nthwise_causal_impact_result_t,
    out_impact: *mut f64,
    out_asymptotic: *mut f64,
    out_mse: *mut f64,
    out_n_lags: *mut usize,
    out_n_nodes: *mut usize,
    out_n_params: *mut usize,
) -> nthwise_status_t {
    ffi_try(|| {
        if res.is_null() {
            return Err(err_null("res"));
        }
        let r = unsafe { &*res };
        let (nl, nn) = r.kl_per_node.dim();
        if !out_impact.is_null() {
            unsafe { *out_impact = r.fit.impact };
        }
        if !out_asymptotic.is_null() {
            unsafe { *out_asymptotic = r.fit.asymptotic };
        }
        if !out_mse.is_null() {
            unsafe { *out_mse = r.fit.mse };
        }
        if !out_n_lags.is_null() {
            unsafe { *out_n_lags = nl };
        }
        if !out_n_nodes.is_null() {
            unsafe { *out_n_nodes = nn };
        }
        if !out_n_params.is_null() {
            unsafe { *out_n_params = r.fit.params.len() };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_causal_impact_result_copy(
    res: *const nthwise_causal_impact_result_t,
    out_params: *mut f64,
    out_fitted: *mut f64,
    out_kl_per_node: *mut f64,
    out_kl_total: *mut f64,
) -> nthwise_status_t {
    ffi_try(|| {
        if res.is_null() {
            return Err(err_null("res"));
        }
        let r = unsafe { &*res };
        if !out_params.is_null() {
            unsafe { copy_to_out(out_params, &r.fit.params, "out_params")? };
        }
        if !out_fitted.is_null() {
            unsafe { copy_to_out(out_fitted, &r.fit.fitted, "out_fitted")? };
        }
        if !out_kl_per_node.is_null() {
            unsafe { copy_array2_rowmajor(out_kl_per_node, &r.kl_per_node, "out_kl_per_node")? };
        }
        if !out_kl_total.is_null() {
            unsafe { copy_to_out(out_kl_total, &r.kl_total, "out_kl_total")? };
        }
        Ok(())
    })
}

// =========================================================================
// Opaque handles: ePID (acib, epid_pair, epid_network)
// =========================================================================

pub struct nthwise_acib_result_t {
    pub(crate) inner: AcibResult,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_acib_result_free(res: *mut nthwise_acib_result_t) {
    if !res.is_null() {
        unsafe { drop(Box::from_raw(res)) };
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct nthwise_acib_summary_t {
    pub n_samples: usize,
    pub k_realized: usize,
    pub n_unique_remainder: usize,
    pub cmi_full: f64,
    pub cmi_embedded: f64,
    pub relative_cmi_loss: f64,
    pub mi_rem_full: f64,
    pub mi_rem_embedded: f64,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_acib_result_summary(
    res: *const nthwise_acib_result_t,
    out: *mut nthwise_acib_summary_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if res.is_null() {
            return Err(err_null("res"));
        }
        if out.is_null() {
            return Err(err_null("out"));
        }
        let r = unsafe { &(*res).inner };
        unsafe {
            *out = nthwise_acib_summary_t {
                n_samples: r.embedding.len(),
                k_realized: r.k_realized,
                n_unique_remainder: r.n_unique_remainder,
                cmi_full: r.cmi_full,
                cmi_embedded: r.cmi_embedded,
                relative_cmi_loss: r.relative_cmi_loss,
                mi_rem_full: r.mi_rem_full,
                mi_rem_embedded: r.mi_rem_embedded,
            };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_acib_result_copy_embedding(
    res: *const nthwise_acib_result_t,
    out_embedding: *mut i64,
) -> nthwise_status_t {
    ffi_try(|| {
        if res.is_null() {
            return Err(err_null("res"));
        }
        unsafe { copy_to_out(out_embedding, &(*res).inner.embedding, "out_embedding") }
    })
}

pub struct nthwise_epid_pair_result_t {
    pub(crate) inner: EpidPairResult,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_epid_pair_result_free(res: *mut nthwise_epid_pair_result_t) {
    if !res.is_null() {
        unsafe { drop(Box::from_raw(res)) };
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct nthwise_epid_pair_summary_t {
    pub source_idx: usize,
    pub target_idx: usize,
    pub n_samples: usize,
    pub k_realized: usize,
    pub redundant: f64,
    pub unique_source: f64,
    pub unique_remainder: f64,
    pub synergistic: f64,
    pub total_mi: f64,
    pub target_entropy: f64,
    pub share_redundant: f64,
    pub share_unique_source: f64,
    pub share_unique_remainder: f64,
    pub share_synergistic: f64,
    pub cmi: f64,
    pub ncmi: f64,
    pub cmi_embedded: f64,
    pub relative_cmi_loss: f64,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_epid_pair_result_summary(
    res: *const nthwise_epid_pair_result_t,
    out: *mut nthwise_epid_pair_summary_t,
) -> nthwise_status_t {
    ffi_try(|| {
        if res.is_null() {
            return Err(err_null("res"));
        }
        if out.is_null() {
            return Err(err_null("out"));
        }
        let r = unsafe { &(*res).inner };
        unsafe {
            *out = nthwise_epid_pair_summary_t {
                source_idx: r.source_idx,
                target_idx: r.target_idx,
                n_samples: r.embedding.len(),
                k_realized: r.k_realized,
                redundant: r.redundant,
                unique_source: r.unique_source,
                unique_remainder: r.unique_remainder,
                synergistic: r.synergistic,
                total_mi: r.total_mi,
                target_entropy: r.target_entropy,
                share_redundant: r.share_redundant,
                share_unique_source: r.share_unique_source,
                share_unique_remainder: r.share_unique_remainder,
                share_synergistic: r.share_synergistic,
                cmi: r.cmi,
                ncmi: r.ncmi,
                cmi_embedded: r.cmi_embedded,
                relative_cmi_loss: r.relative_cmi_loss,
            };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_epid_pair_result_copy_embedding(
    res: *const nthwise_epid_pair_result_t,
    out_embedding: *mut i64,
) -> nthwise_status_t {
    ffi_try(|| {
        if res.is_null() {
            return Err(err_null("res"));
        }
        unsafe { copy_to_out(out_embedding, &(*res).inner.embedding, "out_embedding") }
    })
}

pub struct nthwise_epid_network_result_t {
    pub(crate) inner: EpidNetworkResult,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_epid_network_result_free(
    res: *mut nthwise_epid_network_result_t,
) {
    if !res.is_null() {
        unsafe { drop(Box::from_raw(res)) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_epid_network_result_n_vars(
    res: *const nthwise_epid_network_result_t,
) -> usize {
    if res.is_null() {
        return 0;
    }
    unsafe { (*res).inner.redundant.nrows() }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nthwise_epid_network_result_copy(
    res: *const nthwise_epid_network_result_t,
    out_redundant: *mut f64,
    out_unique_source: *mut f64,
    out_unique_remainder: *mut f64,
    out_synergistic: *mut f64,
    out_total_mi: *mut f64,
    out_share_redundant: *mut f64,
    out_share_unique_source: *mut f64,
    out_share_unique_remainder: *mut f64,
    out_share_synergistic: *mut f64,
    out_cmi: *mut f64,
    out_ncmi: *mut f64,
    out_k_realized: *mut i64,
) -> nthwise_status_t {
    ffi_try(|| {
        if res.is_null() {
            return Err(err_null("res"));
        }
        let r = unsafe { &(*res).inner };
        if !out_redundant.is_null() {
            unsafe { copy_array2_rowmajor(out_redundant, &r.redundant, "out_redundant")? };
        }
        if !out_unique_source.is_null() {
            unsafe {
                copy_array2_rowmajor(out_unique_source, &r.unique_source, "out_unique_source")?;
            }
        }
        if !out_unique_remainder.is_null() {
            unsafe {
                copy_array2_rowmajor(
                    out_unique_remainder,
                    &r.unique_remainder,
                    "out_unique_remainder",
                )?;
            }
        }
        if !out_synergistic.is_null() {
            unsafe { copy_array2_rowmajor(out_synergistic, &r.synergistic, "out_synergistic")? };
        }
        if !out_total_mi.is_null() {
            unsafe { copy_array2_rowmajor(out_total_mi, &r.total_mi, "out_total_mi")? };
        }
        if !out_share_redundant.is_null() {
            unsafe {
                copy_array2_rowmajor(
                    out_share_redundant,
                    &r.share_redundant,
                    "out_share_redundant",
                )?;
            }
        }
        if !out_share_unique_source.is_null() {
            unsafe {
                copy_array2_rowmajor(
                    out_share_unique_source,
                    &r.share_unique_source,
                    "out_share_unique_source",
                )?;
            }
        }
        if !out_share_unique_remainder.is_null() {
            unsafe {
                copy_array2_rowmajor(
                    out_share_unique_remainder,
                    &r.share_unique_remainder,
                    "out_share_unique_remainder",
                )?;
            }
        }
        if !out_share_synergistic.is_null() {
            unsafe {
                copy_array2_rowmajor(
                    out_share_synergistic,
                    &r.share_synergistic,
                    "out_share_synergistic",
                )?;
            }
        }
        if !out_cmi.is_null() {
            unsafe { copy_array2_rowmajor(out_cmi, &r.cmi, "out_cmi")? };
        }
        if !out_ncmi.is_null() {
            unsafe { copy_array2_rowmajor(out_ncmi, &r.ncmi, "out_ncmi")? };
        }
        if !out_k_realized.is_null() {
            unsafe { copy_array2_rowmajor(out_k_realized, &r.k_realized, "out_k_realized")? };
        }
        Ok(())
    })
}
