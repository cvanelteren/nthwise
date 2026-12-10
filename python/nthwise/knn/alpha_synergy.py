"""Alpha-synergy entropy, divergence, and mutual information spectra in nats with KNN."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from .. import _core
from .utils import _f64_2d


def alpha_synergistic_entropy(
    data: NDArray[np.floating],
    alpha: int,
    k: int = 5,
    idxs: tuple[int, ...] | None = None,
    num_samples: int = -1,
    definition: str = "min",
    p: float = np.inf,
    seed: int = 0,
) -> tuple[NDArray[np.floating], float]:
    """Estimate order-alpha synergistic differential entropy in nats on data of shape (d, n_samples).

    Parameters
    ----------
    data : NDArray[np.floating]
        Continuous data array of shape ``(d, n_samples)``.
    alpha : int
        Subset order between ``1`` and the number of selected variables.
    k : int, default=5
        Number of nearest neighbors for differential entropy estimates.
    idxs : tuple[int, ...] | None, default=None
        Row indices of variables to include. Uses all rows when ``None``.
    num_samples : int, default=-1
        Number of random subsets of size ``alpha`` to sample. Enumerates all subsets when ``-1``.
    definition : str, default="min"
        Aggregation rule across subsets: ``"min"``, ``"max"``, or ``"avg"``.
    p : float, default=np.inf
        Minkowski p-norm for neighbor distances. Defaults to Chebyshev distance.
    seed : int, default=0
        Random seed for subset sampling when ``num_samples`` is positive.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise order-alpha synergistic entropy estimates in nats, of shape ``(1, n_samples)``.
    avg : float
        Mean order-alpha synergistic entropy in nats across all samples.
    """
    assert definition in {"min", "max", "avg"}
    ns = None if num_samples == -1 else num_samples
    return _core.knn.alpha_synergistic_entropy(
        _f64_2d(data),
        int(k),
        list(idxs) if idxs is not None else None,
        int(alpha),
        ns,
        definition,
        float(p),
        int(seed),
    )


def partial_entropy_spectra(
    data: NDArray[np.floating],
    k: int = 5,
    idxs: tuple[int, ...] | None = None,
    num_samples: int = -1,
    definition: str = "min",
    p: float = np.inf,
    seed: int = 0,
) -> tuple[NDArray[np.floating], list[float]]:
    """Estimate the partial entropy spectrum across orders 1..m in nats on data of shape (d, n_samples).

    Parameters
    ----------
    data : NDArray[np.floating]
        Continuous data array of shape ``(d, n_samples)``.
    k : int, default=5
        Number of nearest neighbors for differential entropy estimates.
    idxs : tuple[int, ...] | None, default=None
        Row indices of ``m`` variables to include. Uses all rows when ``None``.
    num_samples : int, default=-1
        Number of random subsets sampled per order. Enumerates all subsets when ``-1``.
    definition : str, default="min"
        Aggregation rule across subsets: ``"min"``, ``"max"``, or ``"avg"``.
    p : float, default=np.inf
        Minkowski p-norm for neighbor distances. Defaults to Chebyshev distance.
    seed : int, default=0
        Random seed for subset sampling when ``num_samples`` is positive.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise partial entropy spectrum in nats, of shape ``(m, n_samples)``,
        where row ``alpha - 1`` stores order ``alpha``.
    avg : list[float]
        Mean partial entropy in nats at each order ``1..m``.
    """
    assert definition in {"min", "max", "avg"}
    ns = None if num_samples == -1 else num_samples
    return _core.knn.partial_entropy_spectra(
        _f64_2d(data),
        int(k),
        list(idxs) if idxs is not None else None,
        ns,
        definition,
        float(p),
        int(seed),
    )


def partial_kullback_leibler_spectra(
    posterior_data: NDArray[np.floating],
    prior_data: NDArray[np.floating],
    k: int = 5,
    idxs: tuple[int, ...] | None = None,
    num_samples: int = -1,
    definition: str = "min",
    p: float = np.inf,
    seed: int = 0,
) -> tuple[NDArray[np.floating], list[float]]:
    """Estimate the partial Kullback-Leibler divergence spectrum in nats from data of shape (d, n_samples).

    Parameters
    ----------
    posterior_data : NDArray[np.floating]
        Samples from the posterior distribution ``P`` of shape ``(d, n_posterior)``.
    prior_data : NDArray[np.floating]
        Samples from the prior distribution ``Q`` of shape ``(d, n_prior)``.
        Must match ``posterior_data`` in row count ``d``.
    k : int, default=5
        Number of nearest neighbors in both sample sets.
    idxs : tuple[int, ...] | None, default=None
        Row indices of ``m`` variables to include. Uses all rows when ``None``.
    num_samples : int, default=-1
        Number of random subsets sampled per order. Enumerates all subsets when ``-1``.
    definition : str, default="min"
        Aggregation rule across subsets: ``"min"``, ``"max"``, or ``"avg"``.
    p : float, default=np.inf
        Minkowski p-norm for neighbor distances. Defaults to Chebyshev distance.
    seed : int, default=0
        Random seed for subset sampling when ``num_samples`` is positive.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise partial KL divergence spectrum in nats, of shape ``(m, n_posterior)``.
    avg : list[float]
        Mean partial KL divergence in nats at each order ``1..m``.
    """
    assert definition in {"min", "max", "avg"}
    ns = None if num_samples == -1 else num_samples
    return _core.knn.partial_kullback_leibler_spectra(
        _f64_2d(posterior_data),
        _f64_2d(prior_data),
        int(k),
        list(idxs) if idxs is not None else None,
        ns,
        definition,
        float(p),
        int(seed),
    )


def partial_total_correlation_spectra(
    data: NDArray[np.floating],
    k: int = 5,
    idxs: tuple[int, ...] | None = None,
    num_samples: int = -1,
    definition: str = "min",
    p: float = np.inf,
    seed: int = 0,
) -> tuple[NDArray[np.floating], list[float]]:
    """Estimate the partial total correlation spectrum in nats on data of shape (d, n_samples).

    Parameters
    ----------
    data : NDArray[np.floating]
        Continuous data array of shape ``(d, n_samples)``.
    k : int, default=5
        Number of nearest neighbors for differential entropy estimates.
    idxs : tuple[int, ...] | None, default=None
        Row indices of ``m`` variables to include. Uses all rows when ``None``.
    num_samples : int, default=-1
        Number of random subsets sampled per order. Enumerates all subsets when ``-1``.
    definition : str, default="min"
        Aggregation rule across subsets: ``"min"``, ``"max"``, or ``"avg"``.
    p : float, default=np.inf
        Minkowski p-norm for neighbor distances. Defaults to Chebyshev distance.
    seed : int, default=0
        Random seed for subset sampling when ``num_samples`` is positive.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise partial total correlation spectrum in nats, of shape ``(m, n_samples)``.
    avg : list[float]
        Mean partial total correlation in nats at each order ``1..m``.
    """
    assert definition in {"min", "max", "avg"}
    ns = None if num_samples == -1 else num_samples
    return _core.knn.partial_total_correlation_spectra(
        _f64_2d(data),
        int(k),
        list(idxs) if idxs is not None else None,
        ns,
        definition,
        float(p),
        int(seed),
    )


def partial_information_spectra(
    inputs: tuple[int, ...],
    target: tuple[int, ...],
    data: NDArray[np.floating],
    k: int = 5,
    num_samples: int = -1,
    definition: str = "min",
    p: float = np.inf,
    seed: int = 0,
) -> tuple[NDArray[np.floating], list[float]]:
    """Estimate the partial mutual information spectrum in nats on data of shape (d, n_samples).

    Parameters
    ----------
    inputs : tuple[int, ...]
        Row indices of ``m`` source variables.
    target : tuple[int, ...]
        Row indices of one or more target variables.
    data : NDArray[np.floating]
        Continuous data array of shape ``(d, n_samples)``.
    k : int, default=5
        Number of nearest neighbors for differential entropy estimates.
    num_samples : int, default=-1
        Number of random subsets sampled per order. Enumerates all subsets when ``-1``.
    definition : str, default="min"
        Aggregation rule across subsets: ``"min"``, ``"max"``, or ``"avg"``.
    p : float, default=np.inf
        Minkowski p-norm for neighbor distances. Defaults to Chebyshev distance.
    seed : int, default=0
        Random seed for subset sampling when ``num_samples`` is positive.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise partial mutual information spectrum in nats, of shape ``(m, n_samples)``.
    avg : list[float]
        Mean partial mutual information in nats at each order ``1..m``.
    """
    assert definition in {"min", "max", "avg"}
    ns = None if num_samples == -1 else num_samples
    return _core.knn.partial_information_spectra(
        list(inputs),
        list(target),
        _f64_2d(data),
        int(k),
        ns,
        definition,
        float(p),
        int(seed),
    )
