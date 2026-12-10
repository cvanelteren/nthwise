"""
Information Impact (integrated mutual information, mu_i), Asymptotic Information
(omega_i), Causal Impact (gamma_i), macrostate-partitioned information flows,
exact Markov transition-matrix propagation, Panzeri-Treves decay bias correction,
and initiator/stabilizer node-role classification.

References
----------
- van Elteren, C., Quax, R., & Sloot, P. M. A. (2022).
  Dynamic importance of network nodes is poorly predicted by static structural features.
  Physica A, 593, 126889. https://arxiv.org/abs/1904.06654
- van Elteren, C., Quax, R., & Sloot, P. M. A. (2024).
  Cascades Towards Noise-Induced Transitions on Networks Revealed Using Information Flows.
  Entropy, 26(12), 1050. https://doi.org/10.3390/e26121050
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence
import numpy as np
from numpy.typing import NDArray
from .. import _core
from ..discrete.utils import encode_2d_array


def _f64_1d(arr: Sequence[float] | NDArray[np.floating]) -> NDArray[np.float64]:
    return np.ascontiguousarray(np.asarray(arr, dtype=np.float64).ravel(), dtype=np.float64)


def _f64_2d(arr: NDArray[np.floating]) -> NDArray[np.float64]:
    return np.ascontiguousarray(np.atleast_2d(np.asarray(arr, dtype=np.float64)), dtype=np.float64)


def _f64_3d(arr: NDArray[np.floating]) -> NDArray[np.float64]:
    a = np.asarray(arr, dtype=np.float64)
    assert a.ndim == 3, "Expected a 3D probability tensor of shape (n_lags, n_nodes, n_states)."
    return np.ascontiguousarray(a, dtype=np.float64)


def _i64_1d(arr: Sequence[int] | NDArray[np.integer]) -> NDArray[np.int64]:
    return np.ascontiguousarray(np.asarray(arr, dtype=np.int64).ravel(), dtype=np.int64)


def _i64_2d(arr: NDArray[np.integer]) -> NDArray[np.int64]:
    return np.ascontiguousarray(np.atleast_2d(np.asarray(arr, dtype=np.int64)), dtype=np.int64)


def fit_decay_curve(
    lags: Sequence[float] | NDArray[np.floating],
    values: Sequence[float] | NDArray[np.floating],
    model: str = "double_exp",
    horizon: str = "infinite",
) -> dict[str, Any]:
    """Fit a single information decay curve I(lag) and return impact (mu),
    asymptotic information (omega), fitted parameters, fitted values, and MSE.
    """
    return _core.impact.fit_decay_curve(_f64_1d(lags), _f64_1d(values), model, horizon)


def fit_information_decay(
    mi_curves: NDArray[np.floating],
    lags: Sequence[float] | NDArray[np.floating] | None = None,
    model: str = "double_exp",
    horizon: str = "infinite",
) -> dict[str, Any]:
    """Fit an (n_nodes, n_lags) matrix of information decay curves in parallel."""
    curves = _f64_2d(mi_curves)
    lag_arr = np.arange(curves.shape[1], dtype=np.float64) if lags is None else _f64_1d(lags)
    return _core.impact.fit_information_decay_matrix(curves, lag_arr, model, horizon)


def node_roles(
    impact: Sequence[float] | NDArray[np.floating],
    asymptotic: Sequence[float] | NDArray[np.floating],
) -> NDArray[np.floating]:
    """Dynamical node roles following van Elteren, Quax & Sloot (2024, Eq. 4).

    - For 1D inputs `(n_nodes,)`: computes `r_i = mu*_i - omega*_i` in `[-1, 1]`.
    - For 2D partitioned inputs `(n_partitions, n_nodes)`: computes
      `r_i = max_<S> mu*(s_i | <S>) - max_<S> omega*(s_i | <S>)` in `[-1, 1]`.

    Positive scores identify initiator nodes (high transient information impact);
    negative scores identify stabilizer nodes (high asymptotic memory).
    """
    imp_arr = np.asarray(impact, dtype=np.float64)
    asym_arr = np.asarray(asymptotic, dtype=np.float64)
    if imp_arr.ndim == 2 or asym_arr.ndim == 2:
        return _core.impact.node_roles_partitioned(_f64_2d(imp_arr), _f64_2d(asym_arr))
    return _core.impact.node_roles(_f64_1d(imp_arr), _f64_1d(asym_arr))


def exact_markov_information_decay(
    transition_matrix: NDArray[np.floating],
    state_table: NDArray[np.integer],
    initial_dist: Sequence[float] | NDArray[np.floating] | None = None,
    lags: Iterable[int] | None = None,
    mode: str = "node_to_system",
) -> NDArray[np.floating]:
    """Exact Markov-chain information decay curves (in bits) via matrix-vector
    propagation (van Elteren, Quax & Sloot 2024, Appendix A.5).

    - `mode="node_to_system"` (default): exact `I(s_i^tau : S^{tau + lag})`.
    - `mode="system_to_node"` (`"sink"`): exact `I(s_i^{tau + lag} : S^tau)`.
    """
    p_mat = _f64_2d(transition_matrix)
    st = _i64_2d(state_table)
    init = None if initial_dist is None else _f64_1d(initial_dist)
    lag_list = list(range(30)) if lags is None else [int(l) for l in lags]
    return _core.impact.exact_markov_information_decay(p_mat, st, init, lag_list, mode)


def exact_markov_information_impact(
    transition_matrix: NDArray[np.floating],
    state_table: NDArray[np.integer],
    initial_dist: Sequence[float] | NDArray[np.floating] | None = None,
    lags: Iterable[int] | None = None,
    mode: str = "node_to_system",
    model: str = "double_exp",
    horizon: str = "infinite",
    partition: Sequence[int] | NDArray[np.integer] | None = None,
) -> dict[str, Any]:
    """Exact Markov-chain Information Impact (`mu_i`), Asymptotic Information (`omega_i`),
    and node roles (`r_i`) in bits.

    When `partition` (shape `(n_states,)`) is given, evaluates macrostate-conditioned
    information flows `I(s_i^tau : S^{tau + lag} | <S^tau> = gamma)` (Eq. 3) and
    Eq. 4 initiator/stabilizer roles across all macrostate partitions.
    """
    p_mat = _f64_2d(transition_matrix)
    st = _i64_2d(state_table)
    init = None if initial_dist is None else _f64_1d(initial_dist)
    lag_list = list(range(30)) if lags is None else [int(l) for l in lags]
    if partition is not None:
        return _core.impact.exact_markov_partitioned_information_impact(
            p_mat, st, _i64_1d(partition), init, lag_list, mode, model, horizon
        )
    return _core.impact.exact_markov_information_impact(
        p_mat, st, init, lag_list, mode, model, horizon
    )


def partitioned_information_impact(
    data: NDArray[Any],
    partition: Sequence[int] | NDArray[np.integer],
    lags: Iterable[int] | None = None,
    target_idxs: tuple[int, ...] | None = None,
    source_idxs: tuple[int, ...] | None = None,
    mode: str = "node_to_system",
    model: str = "double_exp",
    horizon: str = "infinite",
    bias_correction: bool = False,
    min_samples: int = 20,
) -> dict[str, Any]:
    """Empirical macrostate-partitioned discrete Information Impact, Asymptotic
    Information, and Eq. (4) node roles (van Elteren et al. 2024, Eqs. 3-4).
    """
    enc, _ = encode_2d_array(data)
    lag_list = list(range(16)) if lags is None else [int(l) for l in lags]
    return _core.impact.discrete_partitioned_information_impact(
        enc,
        _i64_1d(partition),
        lag_list,
        list(target_idxs) if target_idxs is not None else None,
        list(source_idxs) if source_idxs is not None else None,
        mode,
        model,
        horizon,
        bool(bias_correction),
        int(min_samples),
    )


def mutual_information_decay(
    conditional: Mapping[Any, NDArray[np.floating]],
    snapshots: Mapping[Any, float],
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Compute marginal node distributions `px` and lagged mutual information
    decay `mi` (in bits) from conditional transition tensors
    `P(S_i(t + delta) | S(t) = s)` and snapshot weights `P(S(t) = s)`.

    Matches `imi.infcy.mutualInformation(conditional, snapshots)`.
    """
    keys = list(conditional.keys())
    cond_list = [_f64_3d(conditional[k]) for k in keys]
    probs = _f64_1d([float(snapshots[k]) for k in keys])
    return _core.impact.mutual_information_decay_from_conditional(cond_list, probs)


def pt_bayescount(
    probs: Sequence[float] | NDArray[np.floating], nt: int
) -> float:
    """Bayesian support count of Panzeri & Treves (1996)."""
    return float(_core.impact.pt_bayescount(_f64_1d(probs), int(nt)))


def panzeri_treves_decay_bias(
    px: NDArray[np.floating],
    conditional: Mapping[Any, NDArray[np.floating]],
    repeats: int,
) -> NDArray[np.floating]:
    """Panzeri-Treves finite-sample MI bias correction (in bits) for conditional
    transition tensors, matching `imi.utils.stats.panzeriTrevesCorrection`.
    """
    cond_list = [_f64_3d(v) for v in conditional.values()]
    return _core.impact.panzeri_treves_decay_bias(_f64_3d(px), cond_list, int(repeats))


def hellinger_distance(
    p1: NDArray[np.floating], p2: NDArray[np.floating]
) -> NDArray[np.floating]:
    """Hellinger distance along the state axis of two (n_lags, n_nodes, n_states) tensors."""
    return _core.impact.hellinger_distance_curve(_f64_3d(p1), _f64_3d(p2))


def causal_impact(
    p_nudge: NDArray[np.floating],
    p_ctrl: NDArray[np.floating],
    lags: Sequence[float] | NDArray[np.floating] | None = None,
    model: str = "double_exp",
    horizon: str = "infinite",
    bits: bool = True,
) -> dict[str, Any]:
    """Interventional causal impact (Gamma) from nudged vs control probability
    tensors of shape `(n_lags, n_nodes, n_states)` (van Elteren et al. 2022, Eq. 7).
    Defaults to bits (`log2`), matching the paper.
    """
    lag_arg = None if lags is None else _f64_1d(lags)
    return _core.impact.causal_impact(
        _f64_3d(p_nudge), _f64_3d(p_ctrl), lag_arg, model, horizon, bool(bits)
    )


def information_impact_from_conditional(
    conditional: Mapping[Any, NDArray[np.floating]],
    snapshots: Mapping[Any, float],
    repeats: int | None = None,
    lags: Sequence[float] | NDArray[np.floating] | None = None,
    model: str = "double_exp",
    horizon: str = "infinite",
) -> dict[str, Any]:
    """End-to-end information impact & asymptotic information from conditional
    transition tensors and snapshot probabilities.
    """
    px, mi = mutual_information_decay(conditional, snapshots)
    if repeats is not None:
        bias = panzeri_treves_decay_bias(px, conditional, int(repeats))
        mi = np.maximum(mi - bias, 0.0)
    res = fit_information_decay(mi.T, lags=lags, model=model, horizon=horizon)
    res["px"] = px
    return res


__all__ = [
    "fit_decay_curve",
    "fit_information_decay",
    "node_roles",
    "exact_markov_information_decay",
    "exact_markov_information_impact",
    "partitioned_information_impact",
    "mutual_information_decay",
    "pt_bayescount",
    "panzeri_treves_decay_bias",
    "hellinger_distance",
    "causal_impact",
    "information_impact_from_conditional",
]
