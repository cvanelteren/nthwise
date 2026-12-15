"""Shannon information measures for multivariate Gaussian distributions in nats."""

from __future__ import annotations

import math

import numpy as np

from .. import _core
from .._typing import NDArray
from .utils import _f64_2d, _real_array

LN_TWO_PI_E: float = math.log(2.0 * math.pi * math.e)
TWO_PI: float = 2.0 * math.pi
SQRT_TWO_PI: float = math.sqrt(TWO_PI)


def differential_entropy(
    cov: NDArray[np.floating], idxs: tuple[int, ...] | None = None
) -> float:
    """Compute Gaussian differential entropy in nats from a ``(d, d)`` covariance matrix.

    Parameters
    ----------
    cov : NDArray[np.floating]
        Covariance matrix of shape ``(d, d)``.
    idxs : tuple[int, ...] or None, optional
        Variable indices to include. Uses all variables when ``None``.
        Default is ``None``.

    Returns
    -------
    float
        Differential entropy in nats.
    """
    return _core.gaussian.differential_entropy(
        _f64_2d(cov), list(idxs) if idxs is not None else None
    )


def local_differential_entropy(
    data: NDArray[np.floating],
    cov: NDArray[np.floating] | None = None,
    idxs: tuple[int, ...] | None = None,
) -> NDArray[np.floating]:
    """Compute local Gaussian differential entropy in nats for ``(d, n_samples)`` or 1D data.

    On a singular marginal of positive rank, the local score uses density
    on its affine support. A point mass gives negative infinity at the
    observed value. Global differential entropy always uses full-dimensional
    volume, so it is negative infinity for either singular case.

    Parameters
    ----------
    data : NDArray[np.floating]
        Input data of shape ``(d, n_samples)`` or 1D shape ``(n_samples,)``.
    cov : NDArray[np.floating] or None, optional
        Covariance matrix of shape ``(d, d)`` for 2D ``data``. Estimates the
        population covariance (``ddof=0``) from ``data`` when ``None``.
        For 1D ``data``, supply a single variance. Default is ``None``.
    idxs : tuple[int, ...] or None, optional
        Variable indices to include for 2D ``data``. Must be ``None`` for 1D
        ``data``. Uses all variables when ``None``. Default is ``None``.

    Returns
    -------
    NDArray[np.floating]
        Pointwise differential entropy in nats, with shape ``(1, n_samples)``
        for 2D ``data`` or ``(n_samples,)`` for 1D ``data``.
    """
    arr = np.asarray(_real_array(data), dtype=np.float64)
    if arr.ndim == 1:
        if idxs is not None:
            raise ValueError("idxs must be None for 1D data")
        if cov is not None:
            return local_differential_entropy(arr[None, :], cov)[0]
        return _core.gaussian.local_differential_entropy_1d(np.ascontiguousarray(arr))
    c_arg = _f64_2d(cov) if cov is not None else None
    return _core.gaussian.local_differential_entropy(
        np.ascontiguousarray(arr),
        c_arg,
        list(idxs) if idxs is not None else None,
    )


def conditional_entropy(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    cov: NDArray[np.floating],
) -> float:
    """Compute Gaussian conditional differential entropy in nats from a ``(d, d)`` covariance matrix.

    Parameters
    ----------
    idxs_x : tuple[int, ...]
        Indices of target variables ``X``.
    idxs_y : tuple[int, ...]
        Indices of conditioning variables ``Y``.
    cov : NDArray[np.floating]
        Covariance matrix of shape ``(d, d)``.

    Returns
    -------
    float
        Conditional differential entropy ``h(X | Y)`` in nats.
    """
    return _core.gaussian.conditional_entropy(list(idxs_x), list(idxs_y), _f64_2d(cov))


def local_conditional_entropy(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    data: NDArray[np.floating],
    cov: NDArray[np.floating] | None = None,
) -> NDArray[np.floating]:
    """Compute local Gaussian conditional differential entropy in nats for ``(d, n_samples)`` data.

    Local scores use the same volume on the support of ``X`` as
    ``local_differential_entropy``. An empty conditioning group therefore
    gives the marginal scores. A point mass or a further rank loss when
    conditioning on ``Y`` gives negative infinity on the joint support.

    Parameters
    ----------
    idxs_x : tuple[int, ...]
        Indices of target variables ``X``.
    idxs_y : tuple[int, ...]
        Indices of conditioning variables ``Y``.
    data : NDArray[np.floating]
        Data array of shape ``(d, n_samples)``.
    cov : NDArray[np.floating] or None, optional
        Covariance matrix of shape ``(d, d)``, or ``None`` to estimate
        population covariance from ``data``. Default is ``None``.

    Returns
    -------
    NDArray[np.floating]
        Pointwise conditional differential entropy of shape ``(1, n_samples)``
        in nats.
    """
    c_arg = _f64_2d(cov) if cov is not None else None
    return _core.gaussian.local_conditional_entropy(
        list(idxs_x), list(idxs_y), _f64_2d(data), c_arg
    )


def mutual_information(
    idxs_x: tuple[int, ...], idxs_y: tuple[int, ...], cov: NDArray[np.floating]
) -> float:
    """Compute Gaussian mutual information in nats from a ``(d, d)`` covariance matrix.

    Parameters
    ----------
    idxs_x : tuple[int, ...]
        Indices of the first variable set ``X``.
    idxs_y : tuple[int, ...]
        Indices of the second variable set ``Y``.
    cov : NDArray[np.floating]
        Covariance matrix of shape ``(d, d)``.

    Returns
    -------
    float
        Mutual information between ``X`` and ``Y`` in nats.
    """
    return _core.gaussian.mutual_information(list(idxs_x), list(idxs_y), _f64_2d(cov))


def local_mutual_information(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    data: NDArray[np.floating],
    cov: NDArray[np.floating] | None = None,
) -> NDArray[np.floating]:
    """Compute local Gaussian mutual information in nats for ``(d, n_samples)`` data.

    Parameters
    ----------
    idxs_x : tuple[int, ...]
        Indices of the first variable set ``X``.
    idxs_y : tuple[int, ...]
        Indices of the second variable set ``Y``.
    data : NDArray[np.floating]
        Data array of shape ``(d, n_samples)``.
    cov : NDArray[np.floating] or None, optional
        Covariance matrix of shape ``(d, d)``, or ``None`` to estimate
        population covariance from ``data``. Default is ``None``.

    Returns
    -------
    NDArray[np.floating]
        Pointwise mutual information of shape ``(1, n_samples)`` in nats.
    """
    c_arg = _f64_2d(cov) if cov is not None else None
    return _core.gaussian.local_mutual_information(
        list(idxs_x), list(idxs_y), _f64_2d(data), c_arg
    )


def conditional_mutual_information(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    idxs_z: tuple[int, ...],
    cov: NDArray[np.floating],
) -> float:
    """Compute Gaussian conditional mutual information in nats from a ``(d, d)`` covariance matrix.

    Parameters
    ----------
    idxs_x : tuple[int, ...]
        Indices of the first variable set ``X``.
    idxs_y : tuple[int, ...]
        Indices of the second variable set ``Y``.
    idxs_z : tuple[int, ...]
        Indices of the conditioning variable set ``Z``.
    cov : NDArray[np.floating]
        Covariance matrix of shape ``(d, d)``.

    Returns
    -------
    float
        Conditional mutual information between ``X`` and ``Y`` given ``Z``
        in nats.
    """
    return _core.gaussian.conditional_mutual_information(
        list(idxs_x), list(idxs_y), list(idxs_z), _f64_2d(cov)
    )


def local_conditional_mutual_information(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    idxs_z: tuple[int, ...],
    data: NDArray[np.floating],
    cov: NDArray[np.floating] | None = None,
) -> NDArray[np.floating]:
    """Compute local Gaussian conditional mutual information in nats for ``(d, n_samples)`` data.

    Parameters
    ----------
    idxs_x : tuple[int, ...]
        Indices of the first variable set ``X``.
    idxs_y : tuple[int, ...]
        Indices of the second variable set ``Y``.
    idxs_z : tuple[int, ...]
        Indices of the conditioning variable set ``Z``.
    data : NDArray[np.floating]
        Data array of shape ``(d, n_samples)``.
    cov : NDArray[np.floating] or None, optional
        Covariance matrix of shape ``(d, d)``, or ``None`` to estimate
        population covariance from ``data``. Default is ``None``.

    Returns
    -------
    NDArray[np.floating]
        Pointwise conditional mutual information of shape ``(1, n_samples)``
        in nats.
    """
    c_arg = _f64_2d(cov) if cov is not None else None
    return _core.gaussian.local_conditional_mutual_information(
        list(idxs_x), list(idxs_y), list(idxs_z), _f64_2d(data), c_arg
    )


def kullback_leibler_divergence(
    cov_posterior: NDArray[np.floating],
    cov_prior: NDArray[np.floating],
    mu_posterior: NDArray[np.floating] | float = 0,
    mu_prior: NDArray[np.floating] | float = 0,
) -> float:
    """Compute Gaussian Kullback-Leibler divergence in nats between two ``(d, d)`` covariance models.

    Parameters
    ----------
    cov_posterior : NDArray[np.floating]
        Posterior covariance matrix of shape ``(d, d)``.
    cov_prior : NDArray[np.floating]
        Prior covariance matrix of shape ``(d, d)``.
    mu_posterior : NDArray[np.floating] or int or float, optional
        Posterior mean vector of shape ``(d,)``, or a scalar broadcast to all
        ``d`` dimensions. Default is ``0``.
    mu_prior : NDArray[np.floating] or int or float, optional
        Prior mean vector of shape ``(d,)``, or a scalar broadcast to all
        ``d`` dimensions. Default is ``0``.

    Returns
    -------
    float
        Kullback-Leibler divergence ``D_KL(posterior || prior)`` in nats.
    """
    cp = _f64_2d(cov_posterior)
    cq = _f64_2d(cov_prior)
    k = cp.shape[0]

    def mean_vector(value: object, name: str) -> NDArray[np.float64]:
        mean = _real_array(value, name)
        if mean.ndim == 0:
            return np.full(k, mean.item(), dtype=np.float64)
        if mean.ndim != 1:
            raise ValueError(f"{name} must be a scalar or 1D vector.")
        return np.ascontiguousarray(mean, dtype=np.float64)

    mp = mean_vector(mu_posterior, "mu_posterior")
    mq = mean_vector(mu_prior, "mu_prior")
    return _core.gaussian.kullback_leibler_divergence(cp, cq, mp, mq)


def local_kullback_leibler_divergence(
    cov_posterior: NDArray[np.floating],
    cov_prior: NDArray[np.floating],
    data: NDArray[np.floating],
) -> NDArray[np.floating]:
    """Compute local Gaussian Kullback-Leibler divergence in nats for ``(d, n_samples)`` data.

    Both Gaussian models use the sample mean of ``data``. The result is
    ``log p(x) - log q(x)`` for each supplied observation.

    Parameters
    ----------
    cov_posterior : NDArray[np.floating]
        Posterior covariance matrix of shape ``(d, d)``.
    cov_prior : NDArray[np.floating]
        Prior covariance matrix of shape ``(d, d)``.
    data : NDArray[np.floating]
        Data array of shape ``(d, n_samples)``. Both Gaussian densities share
        the sample mean of ``data``.

    Returns
    -------
    NDArray[np.floating]
        Pointwise log-density ratio ``h_prior(x) - h_posterior(x)`` of shape
        ``(1, n_samples)`` in nats.
    """
    return _core.gaussian.local_kullback_leibler_divergence(
        _f64_2d(cov_posterior), _f64_2d(cov_prior), _f64_2d(data)
    )
