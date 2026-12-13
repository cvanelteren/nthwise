"""Normalizing-flow PED, PID, Phi-ID, GID, and I_dep decompositions in nats on `(n_samples, d)` data."""

from __future__ import annotations

from typing import Any, Callable, Iterable
import numpy as np

from .. import _core
from .._typing import NDArray
from ..utils.utils import _representational_complexity
from .utils import _to_f64_2d

Atom = tuple[tuple[int, ...], ...]


def partial_entropy_decomposition(
    data: Any,
    inputs: tuple[int, ...] | None = None,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[dict[Atom, NDArray[np.floating]], dict[Atom, float]]:
    """Compute partial entropy decomposition in nats on `(n_samples, d)` data with normalizing flows.

    Supports 2, 3, or 4 variables using `h_min` differential redundancy on the
    redundancy lattice.

    Parameters
    ----------
    data : array_like
        Training data of shape `(n_samples, d)`.
    inputs : tuple[int, ...] or None, default=None
        Column indices of 2 to 4 variables to decompose. Defaults to all
        columns.
    data_test : array_like or None, default=None
        Optional evaluation data of shape `(n_test, d)`. When `None`, evaluates
        on `data`.
    flow_kwargs : dict[str, Any] or None, default=None
        Optional architecture overrides (`num_layers`, `hidden_features`,
        `dropout_probability`, `seed`).
    train_kwargs : dict[str, Any] or None, default=None
        Optional training overrides (`batch_size`, `lr`, `num_epochs`,
        `weight_decay`, `convergence_threshold`, `alpha`, `seed`).
    verbose : bool, default=False
        Verbosity flag passed to the training configuration.

    Returns
    -------
    ptw : dict[Atom, NDArray[np.floating]]
        Mapping from antichain atoms `tuple[tuple[int, ...], ...]` to 1D
        pointwise partial entropy arrays of shape `(n_eval,)` in nats.
    avg : dict[Atom, float]
        Mapping from antichain atoms to average partial entropy values in nats.
    """
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.partial_entropy_decomposition(
        d,
        list(inputs) if inputs is not None else None,
        dt,
        flow_kwargs,
        train_kwargs,
        bool(verbose),
    )


def partial_information_decomposition(
    inputs: tuple[int, ...],
    target: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    redundancy_function: str = "ipm",
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> Any:
    """Compute partial information decomposition in nats on `(n_samples, d)` data with normalizing flows.

    Supports 2, 3, or 4 source variables with `"ipm"` or `"mmi"` redundancy.

    Parameters
    ----------
    inputs : tuple[int, ...]
        Column indices of 2 to 4 source variables.
    target : tuple[int, ...]
        Column indices of target variables.
    data : array_like
        Training data of shape `(n_samples, d)`.
    data_test : array_like or None, default=None
        Optional evaluation data of shape `(n_test, d)`. When `None`, evaluates
        on `data`.
    redundancy_function : str, default="ipm"
        Redundancy measure: `"ipm"` (pointwise and average) or `"mmi"`
        (average only).
    flow_kwargs : dict[str, Any] or None, default=None
        Optional architecture overrides (`num_layers`, `hidden_features`,
        `dropout_probability`, `seed`).
    train_kwargs : dict[str, Any] or None, default=None
        Optional training overrides (`batch_size`, `lr`, `num_epochs`,
        `weight_decay`, `convergence_threshold`, `alpha`, `seed`).
    verbose : bool, default=False
        Verbosity flag passed to the training configuration.

    Returns
    -------
    result : tuple[dict[Atom, NDArray[np.floating]], dict[Atom, float]] or dict[Atom, float]
        When `redundancy_function="ipm"`, returns `(ptw, avg)` where each
        pointwise array is 1D of shape `(n_eval,)` in nats. When
        `redundancy_function="mmi"`, returns `avg` mapping each atom to its
        average PID value in nats.
    """
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.partial_information_decomposition(
        list(inputs),
        list(target),
        d,
        dt,
        redundancy_function,
        flow_kwargs,
        train_kwargs,
        bool(verbose),
    )


def integrated_information_decomposition(
    inputs: tuple[int, ...],
    target: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    redundancy_function: str = "ipm",
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> Any:
    """Compute integrated information decomposition (Phi-ID) in nats on `(n_samples, d)` data.

    Supports 2 to 4 source variables and 2 or 3 target variables over the
    product redundancy lattice.

    Parameters
    ----------
    inputs : tuple[int, ...]
        Column indices of 2 to 4 source variables.
    target : tuple[int, ...]
        Column indices of 2 or 3 target variables.
    data : array_like
        Training data of shape `(n_samples, d)`.
    data_test : array_like or None, default=None
        Optional evaluation data of shape `(n_test, d)`. When `None`, evaluates
        on `data`.
    redundancy_function : str, default="ipm"
        Redundancy measure: `"ipm"` (pointwise and average) or `"mmi"`
        (average only).
    flow_kwargs : dict[str, Any] or None, default=None
        Optional architecture overrides (`num_layers`, `hidden_features`,
        `dropout_probability`, `seed`).
    train_kwargs : dict[str, Any] or None, default=None
        Optional training overrides (`batch_size`, `lr`, `num_epochs`,
        `weight_decay`, `convergence_threshold`, `alpha`, `seed`).
    verbose : bool, default=False
        Verbosity flag passed to the training configuration.

    Returns
    -------
    result : tuple[dict[tuple[Atom, Atom], NDArray[np.floating]], dict[tuple[Atom, Atom], float]] or dict[tuple[Atom, Atom], float]
        When `redundancy_function="ipm"`, returns `(ptw, avg)` mapping product
        atoms `(source_atom, target_atom)` to 1D pointwise arrays of shape
        `(n_eval,)` and scalar averages in nats. When
        `redundancy_function="mmi"`, returns `avg` in nats.
    """
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.integrated_information_decomposition(
        list(inputs),
        list(target),
        d,
        dt,
        redundancy_function,
        flow_kwargs,
        train_kwargs,
        bool(verbose),
    )


def generalized_information_decomposition(
    inputs: tuple[int, ...],
    data_posterior: Any,
    data_prior: Any,
    data_eval: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[dict[Atom, NDArray[np.floating]], dict[Atom, float]]:
    """Compute generalized information decomposition (GID) of KL divergence in nats on `(n_samples, d)` data.

    Fits subset normalizing flows on posterior and prior samples, evaluates
    both on `data_eval` (or `data_posterior`), and decomposes `D_KL(P || Q)`
    across 2, 3, or 4 variables.

    Parameters
    ----------
    inputs : tuple[int, ...]
        Column indices of 2 to 4 variables to decompose.
    data_posterior : array_like
        Posterior samples of shape `(n_post, d)`.
    data_prior : array_like
        Prior samples of shape `(n_prior, d)`.
    data_eval : array_like or None, default=None
        Optional evaluation samples of shape `(n_eval, d)`. When `None`,
        evaluates on `data_posterior`.
    flow_kwargs : dict[str, Any] or None, default=None
        Optional architecture overrides (`num_layers`, `hidden_features`,
        `dropout_probability`, `seed`).
    train_kwargs : dict[str, Any] or None, default=None
        Optional training overrides (`batch_size`, `lr`, `num_epochs`,
        `weight_decay`, `convergence_threshold`, `alpha`, `seed`).
    verbose : bool, default=False
        Verbosity flag passed to the training configuration.

    Returns
    -------
    ptw : dict[Atom, NDArray[np.floating]]
        Mapping from antichain atoms to 1D pointwise GID arrays of shape
        `(n_eval,)` in nats.
    avg : dict[Atom, float]
        Mapping from antichain atoms to average GID values in nats.
    """
    dp = _to_f64_2d(data_posterior)
    dq = _to_f64_2d(data_prior)
    de = _to_f64_2d(data_eval) if data_eval is not None else None
    return _core.neural.generalized_information_decomposition(
        list(inputs), dp, dq, de, flow_kwargs, train_kwargs, bool(verbose)
    )


def representational_complexity(
    avg: dict[Atom, float], comparator: Callable[[Iterable[int]], int] = min
) -> float:
    """Compute dimensionless representational complexity from a partial decomposition dictionary.

    Weights each antichain atom's source cardinality summary by its normalized
    atom value.

    Parameters
    ----------
    avg : dict[Atom, float]
        Mapping from antichain atoms `tuple[tuple[int, ...], ...]` to scalar
        atom values in nats (or the units of the input decomposition).
    comparator : Callable[[Iterable[int]], int], default=min
        Aggregator over source subset sizes within each atom. Must be `min`,
        `max`, `np.min`, or `np.max`.

    Returns
    -------
    complexity : float
        Dimensionless weighted average source complexity across lattice atoms.
    """
    return _representational_complexity(avg, comparator)


def idep_partial_information_decomposition(
    inputs: tuple[tuple[int, ...], tuple[int, ...]],
    target: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    n_bins: int | None = None,
    seed: int = 0,
    verbose: bool = False,
) -> dict[str, float]:
    """Compute two-predictor `I_dep` PID atoms in nats on `(n_samples, d)` data with normalizing flows.

    The two predictor groups enter the autoregressive models in
    lexicographic index order. Swapping the arguments only swaps the
    unique contributions. The conditional-product approximation draws
    the first group in that order given the target, then fits the
    completed model on the resampled training set. Evaluation rows
    receive an independent draw and are used only for scoring.

    Parameters
    ----------
    inputs : tuple[tuple[int, ...], tuple[int, ...]]
        Pair of column index tuples `(input_0, input_1)` for the two
        predictors.
    target : tuple[int, ...]
        Column indices of target variables.
    data : array_like
        Training data of shape `(n_samples, d)`.
    data_test : array_like or None, default=None
        Optional evaluation data of shape `(n_test, d)`. When `None`, evaluates
        on `data`.
    flow_kwargs : dict[str, Any] or None, default=None
        Optional architecture overrides (`num_layers`, `hidden_features`,
        `dropout_probability`, `seed`).
    train_kwargs : dict[str, Any] or None, default=None
        Optional training overrides (`batch_size`, `lr`, `num_epochs`,
        `weight_decay`, `convergence_threshold`, `alpha`, `seed`).
    n_bins : int or None, default=None
        Number of quantile bins per dimension for pairwise max-ent calibration.
        When `None`, selects an adaptive bin count in `[3, 6]`.
    seed : int, default=0
        Random seed for conditional and joint flow sampling.
    verbose : bool, default=False
        Verbosity flag passed to the training configuration.

    Returns
    -------
    atoms : dict[str, float]
        Dictionary with keys `unq0`, `unq1`, `red`, and `syn` in nats.
    """
    if len(inputs) != 2:
        raise ValueError("I_dep requires exactly two predictors.")
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.idep_partial_information_decomposition(
        list(inputs[0]),
        list(inputs[1]),
        list(target),
        d,
        dt,
        flow_kwargs,
        train_kwargs,
        n_bins,
        seed,
        bool(verbose),
    )
