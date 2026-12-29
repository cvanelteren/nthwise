"""Information impact, asymptotic information, causal impact, and node roles.

Computes exact Markov and discrete empirical information flows in bits, fits
decay curves, applies Panzeri-Treves bias correction, and scores initiator and
stabilizer node roles.

References
----------
van Elteren, C., Quax, R., & Sloot, P. M. A. (2022). Dynamic importance of
network nodes is poorly predicted by static structural features. Physica A,
593, 126889. https://arxiv.org/abs/1904.06654
van Elteren, C., Quax, R., & Sloot, P. M. A. (2024). Cascades Towards
Noise-Induced Transitions on Networks Revealed Using Information Flows.
Entropy, 26(12), 1050. https://doi.org/10.3390/e26121050
"""

from __future__ import annotations

from operator import index
from typing import Any, Iterable, Mapping, Sequence
import numpy as np

from .. import _core
from .._typing import NDArray
from ..utils.utils import _integer_labels, _integer_lags, _real_array
from ..discrete.utils import encode_2d_array
from .mesoscale import (
    BarrierDiagnosticResult,
    BarrierSliceMetrics,
    DiagnosticProvenance,
    MesoscaleDriversResult,
    ScreenAndRankResult,
    barrier_diagnostic,
    mesoscale_drivers,
    screen_and_rank,
)


def _f64_1d(arr: Sequence[float] | NDArray[np.floating]) -> NDArray[np.float64]:
    a = np.asarray(_real_array(arr, "Impact input"), dtype=np.float64)
    if a.ndim != 1:
        raise ValueError("Expected a 1D array.")
    return np.ascontiguousarray(a, dtype=np.float64)


def _f64_2d(arr: NDArray[np.floating]) -> NDArray[np.float64]:
    return np.ascontiguousarray(
        np.atleast_2d(_real_array(arr, "Impact input")), dtype=np.float64
    )


def _f64_3d(arr: NDArray[np.floating]) -> NDArray[np.float64]:
    a = np.asarray(_real_array(arr, "Impact input"), dtype=np.float64)
    if a.ndim != 3:
        raise ValueError(
            "Expected a 3D probability tensor of shape (n_lags, n_nodes, n_states)."
        )
    return np.ascontiguousarray(a, dtype=np.float64)


def _i64_1d(arr: Sequence[int] | NDArray[np.integer]) -> NDArray[np.int64]:
    a = _integer_labels(arr)
    if a.ndim != 1:
        raise ValueError("Expected a 1D integer array.")
    return a


def _i64_2d(arr: NDArray[np.integer]) -> NDArray[np.int64]:
    return np.atleast_2d(_integer_labels(arr))


def fit_decay_curve(
    lags: Sequence[float] | NDArray[np.floating],
    values: Sequence[float] | NDArray[np.floating],
    model: str = "double_exp",
    horizon: str = "infinite",
) -> dict[str, Any]:
    """Fit a single information decay curve over 1D `lags` and `values` of shape `(n_lags,)`.

    Extracts integrated transient information (`impact`) and persistent floor
    (`asymptotic`). The floor has the units of the observations. The area
    has those units times time. The discrete horizons sum unit time steps.
    Exponential fits resolve transients that decay by at least
    1 - exp(-1.5) over the observed window. Slower variation can enter
    the estimated floor. A short or noisy curve may admit several fits.

    Parameters
    ----------
    lags : Sequence[float] or NDArray[np.floating]
        1D array of non-negative lag values of shape `(n_lags,)`.
    values : Sequence[float] or NDArray[np.floating]
        1D array of observed information values of shape `(n_lags,)`.
    model : str, default="double_exp"
        Decay model: `"double_exp"`, `"single_exp"`, `"numerical"`, or
        `"trapz"`.
    horizon : str, default="infinite"
        Integration window for transient impact: `"infinite"` integrates over
        `[lags[0], inf)`, and `"finite"` integrates over `[lags[0], lags[-1]]`.
        For van Elteren et al. (2024, Eqs. 2 and 3), use `"discrete_infinite"`
        or `"discrete_finite"` for unit-step sums including both endpoints.
        The numerical model estimates the floor from the last fifth of the
        data and only supports consecutive lags for a finite discrete sum.

    Returns
    -------
    fit : dict[str, Any]
        Dictionary with keys: `impact` (`float`), `asymptotic` (`float`),
        `params` (`NDArray[np.float64]`: `[omega, b, c, d, e]` for
        `"double_exp"`, `[omega, b, c]` for `"single_exp"`, or `[omega]` for
        `"numerical"`/`"trapz"`), `fitted` (`NDArray[np.float64]` of shape
        `(n_lags,)`), and `mse` (`float`).
    """
    return _core.impact.fit_decay_curve(_f64_1d(lags), _f64_1d(values), model, horizon)


def fit_information_decay(
    mi_curves: NDArray[np.floating],
    lags: Sequence[float] | NDArray[np.floating] | None = None,
    model: str = "double_exp",
    horizon: str = "infinite",
) -> dict[str, Any]:
    """Fit an `(n_nodes, n_lags)` matrix of information decay curves in parallel.

    Computes per-node impact, asymptotic information, and dynamical roles in
    the same units as `mi_curves`.

    Parameters
    ----------
    mi_curves : NDArray[np.floating]
        2D array of observed mutual information decay curves of shape
        `(n_nodes, n_lags)`.
    lags : Sequence[float] or NDArray[np.floating] or None, default=None
        1D array of lag values of shape `(n_lags,)`. Defaults to
        `0.0, 1.0, ..., n_lags - 1`.
    model : str, default="double_exp"
        Decay model: `"double_exp"`, `"single_exp"`, `"numerical"`, or
        `"trapz"`.
    horizon : str, default="infinite"
        Use `"infinite"` or `"finite"` for a continuous integral. For a
        unit-step sum from the first lag select `"discrete_infinite"` or
        `"discrete_finite"`. The finite sum includes the last lag. Numerical
        sums require consecutive lags and a finite horizon.

    Returns
    -------
    result : dict[str, Any]
        Dictionary with keys: `impact` (`NDArray[np.float64]`, shape
        `(n_nodes,)`), `asymptotic` (`NDArray[np.float64]`, shape
        `(n_nodes,)`), `roles` (`NDArray[np.float64]`, shape `(n_nodes,)`),
        `mi_curves` (`NDArray[np.float64]`, shape `(n_nodes, n_lags)`),
        `fitted_curves` (`NDArray[np.float64]`, shape `(n_nodes, n_lags)`),
        `mse` (`NDArray[np.float64]`, shape `(n_nodes,)`), `params`
        (`list[list[float]]` of length `n_nodes`), and `lags`
        (`NDArray[np.float64]`, shape `(n_lags,)`).
    """
    curves = _f64_2d(mi_curves)
    lag_arr = np.arange(curves.shape[1], dtype=np.float64) if lags is None else _f64_1d(lags)
    return _core.impact.fit_information_decay_matrix(curves, lag_arr, model, horizon)


def node_roles(
    impact: Sequence[float] | NDArray[np.floating],
    asymptotic: Sequence[float] | NDArray[np.floating],
) -> NDArray[np.floating]:
    """Compute dimensionless dynamical node roles in `[-1, 1]` from impact and asymptotic arrays.

    Follows van Elteren, Quax, and Sloot (2024, Eq. 4). Positive values mark
    initiator nodes with high transient impact. Negative values mark
    stabilizer nodes with high asymptotic memory.

    Parameters
    ----------
    impact : Sequence[float] or NDArray[np.floating]
        Information impact values of shape `(n_nodes,)` for unpartitioned data
        or `(n_partitions, n_nodes)` for macrostate-partitioned data.
    asymptotic : Sequence[float] or NDArray[np.floating]
        Asymptotic information values matching the shape of `impact`.

    Returns
    -------
    roles : NDArray[np.floating]
        1D array of shape `(n_nodes,)` with values in `[-1, 1]`. For 1D inputs,
        computes `mu*_i - omega*_i` after min-max normalization. For 2D inputs,
        normalizes each matrix to `[0, 1]` and computes
        `max_p mu*[p, i] - max_p omega*[p, i]`.
    """
    imp_arr = np.asarray(_real_array(impact, "impact"), dtype=np.float64)
    asym_arr = np.asarray(_real_array(asymptotic, "asymptotic"), dtype=np.float64)
    if imp_arr.ndim != asym_arr.ndim or imp_arr.ndim not in (1, 2):
        raise ValueError(
            "impact and asymptotic must both be 1D or both be 2D arrays."
        )
    if imp_arr.ndim == 2:
        return _core.impact.node_roles_partitioned(
            np.ascontiguousarray(imp_arr, dtype=np.float64),
            np.ascontiguousarray(asym_arr, dtype=np.float64),
        )
    return _core.impact.node_roles(
        np.ascontiguousarray(imp_arr, dtype=np.float64),
        np.ascontiguousarray(asym_arr, dtype=np.float64),
    )


def exact_markov_information_decay(
    transition_matrix: NDArray[np.floating],
    state_table: NDArray[np.integer],
    initial_dist: Sequence[float] | NDArray[np.floating] | None = None,
    lags: Iterable[int] | None = None,
    mode: str = "node_to_system",
) -> NDArray[np.floating]:
    """Compute exact Markov-chain mutual information decay curves in bits.

    Propagates node-conditioned state distributions through an
    `(n_states, n_states)` row-stochastic transition matrix following van
    Elteren, Quax, and Sloot (2024, Appendix A.5).

    Parameters
    ----------
    transition_matrix : NDArray[np.floating]
        Row-stochastic Markov transition matrix of shape
        `(n_states, n_states)` where entry `[u, v]` is `P(S^{t+1}=v | S^t=u)`.
    state_table : NDArray[np.integer]
        Integer array of shape `(n_states, n_nodes)` giving each node's
        discrete state in every system configuration. Each transition
        matrix index identifies a distinct system state. Identical rows
        here make those states indistinguishable to the observed nodes
        while preserving the full system state in the MI calculation.
    initial_dist : Sequence[float] or NDArray[np.floating] or None, default=None
        Optional initial state distribution of shape `(n_states,)`. Defaults
        to a stationary distribution of `transition_matrix`. When several
        closed classes exist, the default weights each class by the
        probability of reaching it from a uniform start.
    lags : Iterable[int] or None, default=None
        Non-negative integer lags to evaluate. Defaults to `range(30)`.
    mode : str, default="node_to_system"
        Direction of lagged mutual information: `"node_to_system"` (alias
        `"source"`) evaluates `I(s_i^tau : S^{tau + lag})`, and
        `"system_to_node"` (alias `"sink"`) evaluates
        `I(s_i^{tau + lag} : S^tau)`.

    Returns
    -------
    mi_curves : NDArray[np.floating]
        2D array of shape `(n_nodes, n_lags)` giving exact lagged mutual
        information in bits.
    """
    p_mat = _f64_2d(transition_matrix)
    st = _i64_2d(state_table)
    init = None if initial_dist is None else _f64_1d(initial_dist)
    lag_list = list(range(30)) if lags is None else _integer_lags(lags)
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
    """Compute exact Markov-chain information impact, asymptotic information, and node roles in bits.

    Evaluates exact lagged mutual information curves on an
    `(n_states, n_states)` transition matrix and fits them. When `partition`
    is not `None`, conditions on each macrostate partition following van
    Elteren, Quax, and Sloot (2024, Eqs. 3 and 4).

    Parameters
    ----------
    transition_matrix : NDArray[np.floating]
        Row-stochastic Markov transition matrix of shape
        `(n_states, n_states)`.
    state_table : NDArray[np.integer]
        Integer array of shape `(n_states, n_nodes)` mapping each global state
        to per-node discrete states. Each transition matrix index remains
        a distinct system state even if two rows of this table are equal.
    initial_dist : Sequence[float] or NDArray[np.floating] or None, default=None
        Optional initial state distribution of shape `(n_states,)`. Defaults
        to a stationary distribution weighted by absorption probabilities
        from a uniform start.
    lags : Iterable[int] or None, default=None
        Non-negative integer lags to evaluate. Defaults to `range(30)`.
    mode : str, default="node_to_system"
        Direction of lagged mutual information: `"node_to_system"` (alias
        `"source"`) or `"system_to_node"` (alias `"sink"`).
    model : str, default="double_exp"
        Decay model: `"double_exp"`, `"single_exp"`, `"numerical"`, or
        `"trapz"`.
    horizon : str, default="infinite"
        Use `"infinite"` or `"finite"` for a continuous integral. For a
        unit-step sum from the first lag select `"discrete_infinite"` or
        `"discrete_finite"`. The finite sum includes the last lag. Numerical
        sums require consecutive lags and a finite horizon.
    partition : Sequence[int] or NDArray[np.integer] or None, default=None
        Optional 1D integer macrostate labels of shape `(n_states,)`.

    Returns
    -------
    result : dict[str, Any]
        When `partition` is `None`, returns keys `impact` `(n_nodes,)`,
        `asymptotic` `(n_nodes,)`, `roles` `(n_nodes,)`, `mi_curves`
        `(n_nodes, n_lags)`, `fitted_curves` `(n_nodes, n_lags)`, `mse`
        `(n_nodes,)`, `params` (`list[list[float]]`), and `lags` `(n_lags,)`.
        When `partition` is not `None`, returns keys `partitions`
        `(n_partitions,)`, `impact` `(n_partitions, n_nodes)`, `asymptotic`
        `(n_partitions, n_nodes)`, `roles` `(n_nodes,)`, `mi_curves`
        `(n_partitions, n_nodes, n_lags)`, `fitted_curves`
        `(n_partitions, n_nodes, n_lags)`, `mse` `(n_partitions, n_nodes)`,
        and `lags` `(n_lags,)`. Information values are in bits.
    """
    p_mat = _f64_2d(transition_matrix)
    st = _i64_2d(state_table)
    init = None if initial_dist is None else _f64_1d(initial_dist)
    lag_list = list(range(30)) if lags is None else _integer_lags(lags)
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
    """Compute macrostate-partitioned discrete information impact and node roles in bits on `(n_vars, n_samples)` data.

    Estimates empirical lagged mutual information within each macrostate
    partition and fits decay curves following van Elteren, Quax, and Sloot
    (2024, Eqs. 3 and 4). Every lag uses the same starting times
    `0 <= t < n_samples - max(lags)`, grouped by `partition[t]`.
    The unpartitioned estimator uses all `n_samples - lag` pairs at each
    lag, so even a single partition can give a different curve.

    Parameters
    ----------
    data : NDArray[Any]
        Discrete multivariate time series of shape `(n_vars, n_samples)`.
    partition : Sequence[int] or NDArray[np.integer]
        1D integer macrostate labels of shape `(n_samples,)` aligned with the
        time axis of `data`.
    lags : Iterable[int] or None, default=None
        Non-negative integer lags to evaluate. Defaults to `range(16)`.
    target_idxs : tuple[int, ...] or None, default=None
        Row indices of node variables to score. Defaults to all `n_vars` rows.
    source_idxs : tuple[int, ...] or None, default=None
        Row indices forming the system vector. Defaults to all `n_vars` rows.
    mode : str, default="node_to_system"
        Direction of lagged mutual information: `"node_to_system"` (alias
        `"source"`) or `"system_to_node"` (alias `"sink"`).
    model : str, default="double_exp"
        Decay model: `"double_exp"`, `"single_exp"`, `"numerical"`, or
        `"trapz"`.
    horizon : str, default="infinite"
        Use `"infinite"` or `"finite"` for a continuous integral. For a
        unit-step sum from the first lag select `"discrete_infinite"` or
        `"discrete_finite"`. The finite sum includes the last lag. Numerical
        sums require consecutive lags and a finite horizon.
    bias_correction : bool, default=False
        If `True`, subtracts the Miller-Madow finite-sample MI bias in bits
        within each partition.
    min_samples : int, default=20
        Minimum number of valid initial time steps required to keep a
        partition.

    Returns
    -------
    result : dict[str, Any]
        Dictionary with keys `partitions` (`NDArray[np.int64]`, shape
        `(n_partitions,)`), `impact` (`NDArray[np.float64]`, shape
        `(n_partitions, n_targets)`), `asymptotic` (`NDArray[np.float64]`,
        shape `(n_partitions, n_targets)`), `roles` (`NDArray[np.float64]`,
        shape `(n_targets,)`), `mi_curves` (`NDArray[np.float64]`, shape
        `(n_partitions, n_targets, n_lags)`), `fitted_curves`
        (`NDArray[np.float64]`, shape `(n_partitions, n_targets, n_lags)`),
        `mse` (`NDArray[np.float64]`, shape `(n_partitions, n_targets)`), and
        `lags` (`NDArray[np.float64]`, shape `(n_lags,)`). Information values
        are in bits.
    """
    enc, _ = encode_2d_array(data)
    lag_list = list(range(16)) if lags is None else _integer_lags(lags)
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
        min_samples,
    )


def mutual_information_decay(
    conditional: Mapping[Any, NDArray[np.floating]],
    snapshots: Mapping[Any, float],
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Compute marginal node distributions and lagged mutual information decay in bits from conditional tensors.

    Matches `imi.infcy.mutualInformation(conditional, snapshots)` on 3D
    conditional tensors of shape `(n_lags, n_nodes, n_states)`.

    Parameters
    ----------
    conditional : Mapping[Any, NDArray[np.floating]]
        Mapping from snapshot keys to 3D probability tensors of shape
        `(n_lags, n_nodes, n_states)` giving `P(S_i(t + delta) | S(t) = s)`.
    snapshots : Mapping[Any, float]
        Mapping from the same snapshot keys to snapshot probabilities
        `P(S(t) = s)`.

    Returns
    -------
    px : NDArray[np.floating]
        3D marginal probability tensor of shape `(n_lags, n_nodes, n_states)`.
    mi : NDArray[np.floating]
        2D lagged mutual information array of shape `(n_lags, n_nodes)` in
        bits.
    """
    if conditional.keys() != snapshots.keys():
        raise ValueError("Conditional and snapshot keys must match.")
    keys = list(conditional.keys())
    cond_list = [_f64_3d(conditional[k]) for k in keys]
    probs = _f64_1d([float(snapshots[k]) for k in keys])
    return _core.impact.mutual_information_decay_from_conditional(cond_list, probs)


def pt_bayescount(
    probs: Sequence[float] | NDArray[np.floating], nt: int
) -> float:
    """Estimate the Panzeri-Treves Bayesian effective support count from a 1D probability vector.

    Parameters
    ----------
    probs : Sequence[float] or NDArray[np.floating]
        1D discrete probability vector of shape `(n_states,)`.
    nt : int
        Number of trials or sample repeats.

    Returns
    -------
    support_count : float
        Bayesian estimate of the number of occupied states.
    """
    return float(_core.impact.pt_bayescount(_f64_1d(probs), index(nt)))


def panzeri_treves_decay_bias(
    px: NDArray[np.floating],
    conditional: Mapping[Any, NDArray[np.floating]],
    repeats: int,
) -> NDArray[np.floating]:
    """Compute Panzeri-Treves finite-sample mutual information bias in bits for conditional tensors.

    Panzeri and Treves (1996, Eq. 6) use the total trial count in the
    denominator. With balanced sampling this equals repeats times the number
    of snapshots. The support of each conditional uses its own repeat count.

    Parameters
    ----------
    px : NDArray[np.floating]
        3D marginal probability tensor of shape `(n_lags, n_nodes, n_states)`.
    conditional : Mapping[Any, NDArray[np.floating]]
        Mapping from snapshot keys to 3D conditional probability tensors of
        shape `(n_lags, n_nodes, n_states)`.
    repeats : int
        Positive number of simulation repeats per snapshot.

    Returns
    -------
    bias : NDArray[np.floating]
        2D finite-sample mutual information bias array of shape
        `(n_lags, n_nodes)` in bits.
    """
    cond_list = [_f64_3d(v) for v in conditional.values()]
    return _core.impact.panzeri_treves_decay_bias(_f64_3d(px), cond_list, index(repeats))


def hellinger_distance(
    p1: NDArray[np.floating], p2: NDArray[np.floating]
) -> NDArray[np.floating]:
    """Compute the Hellinger distance along the state axis of two `(n_lags, n_nodes, n_states)` tensors.

    Parameters
    ----------
    p1 : NDArray[np.floating]
        First 3D probability tensor of shape `(n_lags, n_nodes, n_states)`.
    p2 : NDArray[np.floating]
        Second 3D probability tensor of shape `(n_lags, n_nodes, n_states)`.

    Returns
    -------
    distance : NDArray[np.floating]
        2D Hellinger distance array of shape `(n_lags, n_nodes)` with values
        in `[0, 1]`.
    """
    return _core.impact.hellinger_distance_curve(_f64_3d(p1), _f64_3d(p2))


def causal_impact(
    p_nudge: NDArray[np.floating],
    p_ctrl: NDArray[np.floating],
    lags: Sequence[float] | NDArray[np.floating] | None = None,
    model: str = "double_exp",
    horizon: str = "infinite",
    bits: bool = True,
) -> dict[str, Any]:
    """Compute interventional causal impact in bits or nats from `(n_lags, n_nodes, n_states)` tensors.

    Evaluates per-node and total KL divergence `D_KL(p_nudge || p_ctrl)` at
    each lag. Use `model="numerical", horizon="discrete_finite"` to sum
    the observed divergences from the end of the intervention as in van
    Elteren, Quax, and Sloot (2022, Eq. 7), truncated to the observed window.
    The fitted discrete sum diverges if its floor is positive and the horizon
    is infinite. Continuous horizons integrate the transient above the floor.
    Positive nudged mass outside control support makes a finite fit impossible.

    Parameters
    ----------
    p_nudge : NDArray[np.floating]
        3D intervened probability tensor of shape `(n_lags, n_nodes, n_states)`.
    p_ctrl : NDArray[np.floating]
        3D unperturbed control probability tensor of shape
        `(n_lags, n_nodes, n_states)`.
    lags : Sequence[float] or NDArray[np.floating] or None, default=None
        Optional 1D lag values of shape `(n_lags,)`. Defaults to
        `0.0, 1.0, ..., n_lags - 1`.
    model : str, default="double_exp"
        Decay model: `"double_exp"`, `"single_exp"`, `"numerical"`, or
        `"trapz"`.
    horizon : str, default="infinite"
        Use `"infinite"` or `"finite"` for a continuous integral. For a
        unit-step sum from the first lag select `"discrete_infinite"` or
        `"discrete_finite"`. The finite sum includes the last lag. Numerical
        sums require consecutive lags and a finite horizon.
    bits : bool, default=True
        If `True`, computes KL divergence in bits (`log2`). If `False`, uses
        nats (`ln`).

    Returns
    -------
    result : dict[str, Any]
        Dictionary with keys: `impact` (`float`), `asymptotic` (`float`),
        `params` (`NDArray[np.float64]`), `fitted` (`NDArray[np.float64]`,
        shape `(n_lags,)`), `mse` (`float`), `kl_per_node`
        (`NDArray[np.float64]`, shape `(n_lags, n_nodes)`), and `kl_total`
        (`NDArray[np.float64]`, shape `(n_lags,)`).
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
    """Compute information impact, asymptotic information, and node roles in bits from conditional tensors.

    Computes lagged mutual information from `(n_lags, n_nodes, n_states)`
    conditional transition tensors, optionally applies Panzeri-Treves bias
    correction, and fits per-node decay curves.

    Parameters
    ----------
    conditional : Mapping[Any, NDArray[np.floating]]
        Mapping from snapshot keys to 3D probability tensors of shape
        `(n_lags, n_nodes, n_states)`.
    snapshots : Mapping[Any, float]
        Mapping from the same snapshot keys to snapshot probabilities.
    repeats : int or None, default=None
        Number of simulation repeats per positive-probability snapshot.
        The correction assumes balanced sampling. It ignores zero-weight
        snapshots and clips negative estimates to zero before fitting.
    lags : Sequence[float] or NDArray[np.floating] or None, default=None
        Optional 1D lag values of shape `(n_lags,)`. Defaults to
        `0.0, 1.0, ..., n_lags - 1`.
    model : str, default="double_exp"
        Decay model: `"double_exp"`, `"single_exp"`, `"numerical"`, or
        `"trapz"`.
    horizon : str, default="infinite"
        Use `"infinite"` or `"finite"` for a continuous integral. For a
        unit-step sum from the first lag select `"discrete_infinite"` or
        `"discrete_finite"`. The finite sum includes the last lag. Numerical
        sums require consecutive lags and a finite horizon.

    Returns
    -------
    result : dict[str, Any]
        Dictionary from `fit_information_decay` with keys `impact`,
        `asymptotic`, `roles`, `mi_curves`, `fitted_curves`, `mse`, `params`,
        `lags` (all information values in bits), plus `px`
        (`NDArray[np.float64]`, shape `(n_lags, n_nodes, n_states)`).
    """
    px, mi = mutual_information_decay(conditional, snapshots)
    if repeats is not None:
        observed = {k: v for k, v in conditional.items() if snapshots[k] > 0.0}
        bias = panzeri_treves_decay_bias(px, observed, repeats)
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
    "DiagnosticProvenance",
    "MesoscaleDriversResult",
    "BarrierSliceMetrics",
    "BarrierDiagnosticResult",
    "ScreenAndRankResult",
    "mesoscale_drivers",
    "barrier_diagnostic",
    "screen_and_rank",
]
