"""Normalizing-flow Shannon information measures in nats on `(n_samples, d)` data."""

from __future__ import annotations

from typing import Any
import numpy as np
from numpy.typing import NDArray
from .. import _core
from .utils import _to_f64_2d, NormalizingFlow


def differential_entropy(
    idxs: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float, NormalizingFlow]:
    """Estimate differential entropy `h(X)` in nats on `(n_samples, d)` data with a normalizing flow.

    Parameters
    ----------
    idxs : tuple[int, ...]
        Column indices selecting `X` from `data`.
    data : array_like
        Training data of shape `(n_samples, d)` or `(n_samples,)`.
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
    ptw : NDArray[np.floating]
        1D array of pointwise differential entropies of shape `(n_eval,)` in
        nats.
    avg : float
        Average differential entropy in nats.
    flow : NormalizingFlow
        Trained normalizing flow modeling `p(X)`.
    """
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.differential_entropy(
        list(idxs), d, dt, flow_kwargs, train_kwargs, bool(verbose)
    )


def conditional_entropy(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float, NormalizingFlow]:
    """Estimate conditional differential entropy `h(X | Y)` in nats on `(n_samples, d)` data.

    Parameters
    ----------
    idxs_x : tuple[int, ...]
        Column indices selecting target variables `X`.
    idxs_y : tuple[int, ...]
        Column indices selecting conditioning context `Y`.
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
    verbose : bool, default=False
        Verbosity flag passed to the training configuration.

    Returns
    -------
    ptw : NDArray[np.floating]
        1D array of pointwise conditional entropies of shape `(n_eval,)` in
        nats.
    avg : float
        Average conditional differential entropy in nats.
    flow : NormalizingFlow
        Trained conditional normalizing flow modeling `p(X | Y)`.
    """
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.conditional_entropy(
        list(idxs_x), list(idxs_y), d, dt, flow_kwargs, train_kwargs, bool(verbose)
    )


def mutual_information(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    """Estimate mutual information `I(X; Y)` in nats on `(n_samples, d)` data with normalizing flows.

    Evaluates `h(X) - h(X | Y)` using a marginal flow and a conditional flow.

    Parameters
    ----------
    idxs_x : tuple[int, ...]
        Column indices selecting subset `X`.
    idxs_y : tuple[int, ...]
        Column indices selecting subset `Y`.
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
    verbose : bool, default=False
        Verbosity flag passed to the training configuration.

    Returns
    -------
    ptw : NDArray[np.floating]
        1D array of pointwise mutual information values of shape `(n_eval,)`
        in nats.
    avg : float
        Average mutual information in nats.
    """
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.mutual_information(
        list(idxs_x), list(idxs_y), d, dt, flow_kwargs, train_kwargs, bool(verbose)
    )


def conditional_mutual_information(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    idxs_z: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    """Estimate conditional mutual information `I(X; Y | Z)` in nats on `(n_samples, d)` data.

    Evaluates `h(X | Z) - h(X | Y, Z)` with conditional normalizing flows.

    Parameters
    ----------
    idxs_x : tuple[int, ...]
        Column indices selecting subset `X`.
    idxs_y : tuple[int, ...]
        Column indices selecting subset `Y`.
    idxs_z : tuple[int, ...]
        Column indices selecting conditioning subset `Z`.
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
    verbose : bool, default=False
        Verbosity flag passed to the training configuration.

    Returns
    -------
    ptw : NDArray[np.floating]
        1D array of pointwise conditional mutual information values of shape
        `(n_eval,)` in nats.
    avg : float
        Average conditional mutual information in nats.
    """
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.conditional_mutual_information(
        list(idxs_x),
        list(idxs_y),
        list(idxs_z),
        d,
        dt,
        flow_kwargs,
        train_kwargs,
        bool(verbose),
    )


def kullback_leibler_divergence(
    flow_posterior: NormalizingFlow,
    flow_prior: NormalizingFlow,
    n_samples: int = 10_000,
    seed: int = 0,
) -> tuple[NDArray[np.floating], float]:
    """Estimate KL divergence `D_KL(P || Q)` in nats between two trained normalizing flows.

    Draws `n_samples` Monte Carlo samples of shape `(n_samples, d)` from
    `flow_posterior` and evaluates `log p(x) - log q(x)`.

    Parameters
    ----------
    flow_posterior : NormalizingFlow
        Trained normalizing flow representing posterior distribution `P`.
    flow_prior : NormalizingFlow
        Trained normalizing flow representing prior distribution `Q` with the
        same feature dimension as `flow_posterior`.
    n_samples : int, default=10000
        Number of Monte Carlo samples drawn from `flow_posterior`.
    seed : int, default=0
        Random seed for sampling from `flow_posterior`.

    Returns
    -------
    ptw : NDArray[np.floating]
        1D array of pointwise log-density ratios of shape `(n_samples,)` in
        nats.
    avg : float
        Monte Carlo estimate of `D_KL(P || Q)` in nats.
    """
    return _core.neural.kullback_leibler_divergence(
        flow_posterior, flow_prior, int(n_samples), int(seed)
    )
