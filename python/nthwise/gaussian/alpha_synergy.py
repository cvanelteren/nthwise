"""Alpha-synergy entropy and partial information spectra for multivariate Gaussian data in nats."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from .. import _core
from .utils import _f64_2d


def alpha_synergistic_entropy(
    data: NDArray[np.floating],
    alpha: int,
    cov: NDArray[np.floating] | None = None,
    idxs: tuple[int, ...] | None = None,
    num_samples: int = -1,
    definition: str = "min",
    seed: int = 0,
) -> tuple[NDArray[np.floating], float]:
    """Compute Gaussian alpha-synergistic differential entropy in nats for ``(d, n_samples)`` data.

    Parameters
    ----------
    data : NDArray[np.floating]
        Data array of shape ``(d, n_samples)``.
    alpha : int
        Subset order in ``1..n``, where ``n`` is the number of selected
        variables.
    cov : NDArray[np.floating] or None, optional
        Covariance matrix of shape ``(d, d)``, or ``None`` to estimate
        population covariance from ``data``. Default is ``None``.
    idxs : tuple[int, ...] or None, optional
        Variable indices to include. Uses all variables when ``None``.
        Default is ``None``.
    num_samples : int, optional
        Number of random subsets of size ``alpha`` to sample (deduplicated),
        or ``-1`` to enumerate all combinations. Default is ``-1``.
    definition : str, optional
        Aggregation rule across subsets: ``"min"``, ``"max"``, or ``"avg"``.
        Default is ``"min"``.
    seed : int, optional
        Random seed used when ``num_samples != -1``. Default is ``0``.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise alpha-synergistic entropy of shape ``(1, n_samples)`` in
        nats.
    avg : float
        Sample mean of ``ptw`` in nats.
    """
    assert definition in {"min", "max", "avg"}
    c_arg = _f64_2d(cov) if cov is not None else None
    ns = None if num_samples == -1 else num_samples
    return _core.gaussian.alpha_synergistic_entropy(
        _f64_2d(data),
        c_arg,
        list(idxs) if idxs is not None else None,
        alpha,
        ns,
        definition,
        seed,
    )


def partial_entropy_spectra(
    data: NDArray[np.floating],
    cov: NDArray[np.floating] | None = None,
    idxs: tuple[int, ...] | None = None,
    num_samples: int = -1,
    definition: str = "min",
    seed: int = 0,
) -> tuple[NDArray[np.floating], list[float]]:
    """Compute Gaussian partial entropy spectra across orders in nats for ``(d, n_samples)`` data.

    Parameters
    ----------
    data : NDArray[np.floating]
        Data array of shape ``(d, n_samples)``.
    cov : NDArray[np.floating] or None, optional
        Covariance matrix of shape ``(d, d)``, or ``None`` to estimate
        population covariance from ``data``. Default is ``None``.
    idxs : tuple[int, ...] or None, optional
        Variable indices to include. Uses all variables when ``None``.
        Default is ``None``.
    num_samples : int, optional
        Number of random subsets sampled per order ``alpha``, or ``-1`` to
        enumerate all combinations. Default is ``-1``.
    definition : str, optional
        Aggregation rule across subsets: ``"min"``, ``"max"``, or ``"avg"``.
        Default is ``"min"``.
    seed : int, optional
        Base random seed used when ``num_samples != -1``. Default is ``0``.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise partial entropy spectra of shape ``(n, n_samples)`` in
        nats, where row ``alpha - 1`` gives order ``alpha`` and ``n`` is the
        number of selected variables.
    avg : list[float]
        Sample mean partial entropy at each order ``1..n`` in nats.
    """
    assert definition in {"min", "max", "avg"}
    c_arg = _f64_2d(cov) if cov is not None else None
    ns = None if num_samples == -1 else num_samples
    return _core.gaussian.partial_entropy_spectra(
        _f64_2d(data),
        c_arg,
        list(idxs) if idxs is not None else None,
        ns,
        definition,
        seed,
    )


def partial_kullback_leibler_spectra(
    data: NDArray[np.floating],
    cov_posterior: NDArray[np.floating],
    cov_prior: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    num_samples: int = -1,
    definition: str = "min",
    seed: int = 0,
) -> tuple[NDArray[np.floating], list[float]]:
    """Compute Gaussian partial Kullback-Leibler divergence spectra in nats for ``(d, n_samples)`` data.

    Parameters
    ----------
    data : NDArray[np.floating]
        Data array of shape ``(d, n_samples)``.
    cov_posterior : NDArray[np.floating]
        Posterior covariance matrix of shape ``(d, d)``.
    cov_prior : NDArray[np.floating]
        Prior covariance matrix of shape ``(d, d)``.
    idxs : tuple[int, ...] or None, optional
        Variable indices to include. Uses all variables when ``None``.
        Default is ``None``.
    num_samples : int, optional
        Number of random subsets sampled per order ``alpha``, or ``-1`` to
        enumerate all combinations. Default is ``-1``.
    definition : str, optional
        Aggregation rule across subsets: ``"min"``, ``"max"``, or ``"avg"``.
        Default is ``"min"``.
    seed : int, optional
        Base random seed used when ``num_samples != -1``. Default is ``0``.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise partial KL divergence spectra of shape ``(n, n_samples)``
        in nats, computed as prior minus posterior partial entropy spectra.
    avg : list[float]
        Sample mean partial KL divergence at each order ``1..n`` in nats.
    """
    assert definition in {"min", "max", "avg"}
    ns = None if num_samples == -1 else num_samples
    return _core.gaussian.partial_kullback_leibler_spectra(
        _f64_2d(data),
        _f64_2d(cov_posterior),
        _f64_2d(cov_prior),
        list(idxs) if idxs is not None else None,
        ns,
        definition,
        seed,
    )


def partial_total_correlation_spectra(
    data: NDArray[np.floating],
    cov: NDArray[np.floating] | None = None,
    idxs: tuple[int, ...] | None = None,
    num_samples: int = -1,
    definition: str = "min",
    seed: int = 0,
) -> tuple[NDArray[np.floating], list[float]]:
    """Compute Gaussian partial total correlation spectra in nats for ``(d, n_samples)`` data.

    Parameters
    ----------
    data : NDArray[np.floating]
        Data array of shape ``(d, n_samples)``.
    cov : NDArray[np.floating] or None, optional
        Covariance matrix of shape ``(d, d)``, or ``None`` to estimate
        population covariance from ``data``. Default is ``None``.
    idxs : tuple[int, ...] or None, optional
        Variable indices to include. Uses all variables when ``None``.
        Default is ``None``.
    num_samples : int, optional
        Number of random subsets sampled per order ``alpha``, or ``-1`` to
        enumerate all combinations. Default is ``-1``.
    definition : str, optional
        Aggregation rule across subsets: ``"min"``, ``"max"``, or ``"avg"``.
        Default is ``"min"``.
    seed : int, optional
        Base random seed used when ``num_samples != -1``. Default is ``0``.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise partial total correlation spectra of shape
        ``(n, n_samples)`` in nats, evaluated against the diagonal
        independent covariance prior.
    avg : list[float]
        Sample mean partial total correlation at each order ``1..n`` in nats.
    """
    assert definition in {"min", "max", "avg"}
    c_arg = _f64_2d(cov) if cov is not None else None
    ns = None if num_samples == -1 else num_samples
    return _core.gaussian.partial_total_correlation_spectra(
        _f64_2d(data),
        c_arg,
        list(idxs) if idxs is not None else None,
        ns,
        definition,
        seed,
    )


def partial_information_spectra(
    inputs: tuple[int, ...],
    target: tuple[int, ...],
    data: NDArray[np.floating],
    cov: NDArray[np.floating] | None = None,
    num_samples: int = -1,
    definition: str = "min",
    seed: int = 0,
) -> tuple[NDArray[np.floating], list[float]]:
    """Compute Gaussian partial mutual information spectra in nats for ``(d, n_samples)`` data.

    Parameters
    ----------
    inputs : tuple[int, ...]
        Indices of source variables.
    target : tuple[int, ...]
        Indices of target variables.
    data : NDArray[np.floating]
        Data array of shape ``(d, n_samples)``.
    cov : NDArray[np.floating] or None, optional
        Covariance matrix of shape ``(d, d)``, or ``None`` to estimate
        population covariance from ``data``. Default is ``None``.
    num_samples : int, optional
        Number of random subsets sampled per order ``alpha``, or ``-1`` to
        enumerate all combinations. Default is ``-1``.
    definition : str, optional
        Aggregation rule across subsets: ``"min"``, ``"max"``, or ``"avg"``.
        Default is ``"min"``.
    seed : int, optional
        Base random seed used when ``num_samples != -1``. Default is ``0``.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise partial information spectra of shape
        ``(len(inputs), n_samples)`` in nats.
    avg : list[float]
        Sample mean partial information at each order ``1..len(inputs)`` in
        nats.
    """
    assert definition in {"min", "max", "avg"}
    c_arg = _f64_2d(cov) if cov is not None else None
    ns = None if num_samples == -1 else num_samples
    return _core.gaussian.partial_information_spectra(
        list(inputs), list(target), _f64_2d(data), c_arg, ns, definition, seed
    )
