"""Normalizing-flow alpha-synergy and partial information spectra in nats on `(n_samples, d)` data."""

from __future__ import annotations

from typing import Any
import numpy as np
from numpy.typing import NDArray
from .. import _core
from .utils import _to_f64_2d


def alpha_synergistic_entropy(
    idxs: tuple[int, ...],
    data: Any,
    alpha: int,
    data_test: Any = None,
    num_samples: int = -1,
    definition: str = "min",
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    seed: int = 0,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    """Compute alpha-synergistic differential entropy in nats on `(n_samples, d)` data with normalizing flows.

    Parameters
    ----------
    idxs : tuple[int, ...]
        Column indices of variables to include.
    data : array_like
        Training data of shape `(n_samples, d)`.
    alpha : int
        Synergy order in `1..len(idxs)`.
    data_test : array_like or None, default=None
        Optional evaluation data of shape `(n_test, d)`. When `None`, evaluates
        on `data`.
    num_samples : int, default=-1
        Number of random subsets of size `alpha` to draw. Set `-1` to evaluate
        all combinations.
    definition : str, default="min"
        Aggregation rule across subsets of size `alpha`: `"min"`, `"max"`, or
        `"avg"`.
    flow_kwargs : dict[str, Any] or None, default=None
        Optional architecture overrides (`num_layers`, `hidden_features`,
        `dropout_probability`, `seed`).
    train_kwargs : dict[str, Any] or None, default=None
        Optional training overrides (`batch_size`, `lr`, `num_epochs`,
        `weight_decay`, `convergence_threshold`, `alpha`, `seed`).
    seed : int, default=0
        Random seed for subset sampling when `num_samples > 0`.
    verbose : bool, default=False
        Verbosity flag passed to the training configuration.

    Returns
    -------
    ptw : NDArray[np.floating]
        1D array of pointwise alpha-synergistic entropies of shape `(n_eval,)`
        in nats.
    avg : float
        Average alpha-synergistic entropy in nats.
    """
    assert definition in {"min", "max", "avg"}
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    ns = None if num_samples == -1 else num_samples
    return _core.neural.alpha_synergistic_entropy(
        list(idxs),
        d,
        dt,
        int(alpha),
        ns,
        definition,
        flow_kwargs,
        train_kwargs,
        int(seed),
        bool(verbose),
    )


def partial_entropy_spectra(
    idxs: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    num_samples: int = -1,
    definition: str = "min",
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    seed: int = 0,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], list[float]]:
    """Compute partial entropy spectra across orders `1..len(idxs)` in nats on `(n_samples, d)` data.

    Parameters
    ----------
    idxs : tuple[int, ...]
        Column indices of variables to include.
    data : array_like
        Training data of shape `(n_samples, d)`.
    data_test : array_like or None, default=None
        Optional evaluation data of shape `(n_test, d)`. When `None`, evaluates
        on `data`.
    num_samples : int, default=-1
        Number of random subsets sampled per order. Set `-1` to evaluate all
        combinations.
    definition : str, default="min"
        Aggregation rule across subsets: `"min"`, `"max"`, or `"avg"`.
    flow_kwargs : dict[str, Any] or None, default=None
        Optional architecture overrides (`num_layers`, `hidden_features`,
        `dropout_probability`, `seed`).
    train_kwargs : dict[str, Any] or None, default=None
        Optional training overrides (`batch_size`, `lr`, `num_epochs`,
        `weight_decay`, `convergence_threshold`, `alpha`, `seed`).
    seed : int, default=0
        Random seed for subset sampling when `num_samples > 0`.
    verbose : bool, default=False
        Verbosity flag passed to the training configuration.

    Returns
    -------
    ptw : NDArray[np.floating]
        2D array of pointwise partial entropy spectra of shape
        `(len(idxs), n_eval)` in nats.
    avg : list[float]
        Average partial entropy spectrum of length `len(idxs)` in nats.
    """
    assert definition in {"min", "max", "avg"}
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    ns = None if num_samples == -1 else num_samples
    return _core.neural.partial_entropy_spectra(
        list(idxs),
        d,
        dt,
        ns,
        definition,
        flow_kwargs,
        train_kwargs,
        int(seed),
        bool(verbose),
    )


def partial_kullback_leibler_spectra(
    idxs: tuple[int, ...],
    data_posterior: Any,
    data_prior: Any,
    data_eval: Any = None,
    num_samples: int = -1,
    definition: str = "min",
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    seed: int = 0,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], list[float]]:
    """Compute partial KL divergence spectra across orders `1..len(idxs)` in nats on `(n_samples, d)` data.

    Parameters
    ----------
    idxs : tuple[int, ...]
        Column indices of variables to include.
    data_posterior : array_like
        Posterior samples of shape `(n_post, d)`.
    data_prior : array_like
        Prior samples of shape `(n_prior, d)`.
    data_eval : array_like or None, default=None
        Optional evaluation samples of shape `(n_eval, d)`. When `None`,
        evaluates on `data_posterior`.
    num_samples : int, default=-1
        Number of random subsets sampled per order. Set `-1` to evaluate all
        combinations.
    definition : str, default="min"
        Aggregation rule across subsets: `"min"`, `"max"`, or `"avg"`.
    flow_kwargs : dict[str, Any] or None, default=None
        Optional architecture overrides (`num_layers`, `hidden_features`,
        `dropout_probability`, `seed`).
    train_kwargs : dict[str, Any] or None, default=None
        Optional training overrides (`batch_size`, `lr`, `num_epochs`,
        `weight_decay`, `convergence_threshold`, `alpha`, `seed`).
    seed : int, default=0
        Random seed for subset sampling when `num_samples > 0`.
    verbose : bool, default=False
        Verbosity flag passed to the training configuration.

    Returns
    -------
    ptw : NDArray[np.floating]
        2D array of pointwise partial KL spectra of shape `(len(idxs), n_eval)`
        in nats.
    avg : list[float]
        Average partial KL spectrum of length `len(idxs)` in nats.
    """
    assert definition in {"min", "max", "avg"}
    dp = _to_f64_2d(data_posterior)
    dq = _to_f64_2d(data_prior)
    de = _to_f64_2d(data_eval) if data_eval is not None else None
    ns = None if num_samples == -1 else num_samples
    return _core.neural.partial_kullback_leibler_spectra(
        list(idxs),
        dp,
        dq,
        de,
        ns,
        definition,
        flow_kwargs,
        train_kwargs,
        int(seed),
        bool(verbose),
    )


def partial_total_correlation_spectra(
    idxs: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    num_samples: int = -1,
    definition: str = "min",
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    seed: int = 0,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], list[float]]:
    """Compute partial total correlation spectra across orders `1..len(idxs)` in nats on `(n_samples, d)` data.

    Parameters
    ----------
    idxs : tuple[int, ...]
        Column indices of variables to include.
    data : array_like
        Training data of shape `(n_samples, d)`.
    data_test : array_like or None, default=None
        Optional evaluation data of shape `(n_test, d)`. When `None`, evaluates
        on `data`.
    num_samples : int, default=-1
        Number of random subsets sampled per order. Set `-1` to evaluate all
        combinations.
    definition : str, default="min"
        Aggregation rule across subsets: `"min"`, `"max"`, or `"avg"`.
    flow_kwargs : dict[str, Any] or None, default=None
        Optional architecture overrides (`num_layers`, `hidden_features`,
        `dropout_probability`, `seed`).
    train_kwargs : dict[str, Any] or None, default=None
        Optional training overrides (`batch_size`, `lr`, `num_epochs`,
        `weight_decay`, `convergence_threshold`, `alpha`, `seed`).
    seed : int, default=0
        Random seed for subset sampling when `num_samples > 0`.
    verbose : bool, default=False
        Verbosity flag passed to the training configuration.

    Returns
    -------
    ptw : NDArray[np.floating]
        2D array of pointwise partial total correlation spectra of shape
        `(len(idxs), n_eval)` in nats.
    avg : list[float]
        Average partial total correlation spectrum of length `len(idxs)` in
        nats.
    """
    assert definition in {"min", "max", "avg"}
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    ns = None if num_samples == -1 else num_samples
    return _core.neural.partial_total_correlation_spectra(
        list(idxs),
        d,
        dt,
        ns,
        definition,
        flow_kwargs,
        train_kwargs,
        int(seed),
        bool(verbose),
    )


def partial_information_spectra(
    inputs: tuple[int, ...],
    target: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    num_samples: int = -1,
    definition: str = "min",
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    seed: int = 0,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], list[float]]:
    """Compute partial mutual information spectra across orders `1..len(inputs)` in nats on `(n_samples, d)` data.

    Parameters
    ----------
    inputs : tuple[int, ...]
        Column indices of source variables.
    target : tuple[int, ...]
        Column indices of target variables.
    data : array_like
        Training data of shape `(n_samples, d)`.
    data_test : array_like or None, default=None
        Optional evaluation data of shape `(n_test, d)`. When `None`, evaluates
        on `data`.
    num_samples : int, default=-1
        Number of random subsets sampled per order. Set `-1` to evaluate all
        combinations.
    definition : str, default="min"
        Aggregation rule across subsets: `"min"`, `"max"`, or `"avg"`.
    flow_kwargs : dict[str, Any] or None, default=None
        Optional architecture overrides (`num_layers`, `hidden_features`,
        `dropout_probability`, `seed`).
    train_kwargs : dict[str, Any] or None, default=None
        Optional training overrides (`batch_size`, `lr`, `num_epochs`,
        `weight_decay`, `convergence_threshold`, `alpha`, `seed`).
    seed : int, default=0
        Random seed for subset sampling when `num_samples > 0`.
    verbose : bool, default=False
        Verbosity flag passed to the training configuration.

    Returns
    -------
    ptw : NDArray[np.floating]
        2D array of pointwise partial information spectra of shape
        `(len(inputs), n_eval)` in nats.
    avg : list[float]
        Average partial information spectrum of length `len(inputs)` in nats.
    """
    assert definition in {"min", "max", "avg"}
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    ns = None if num_samples == -1 else num_samples
    return _core.neural.partial_information_spectra(
        list(inputs),
        list(target),
        d,
        dt,
        ns,
        definition,
        flow_kwargs,
        train_kwargs,
        int(seed),
        bool(verbose),
    )
