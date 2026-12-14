"""Multivariate mutual information and higher-order Gaussian measures in nats."""

from __future__ import annotations

import numpy as np

from .. import _core
from .._typing import NDArray
from .utils import _f64_2d


def local_total_correlation(
    data: NDArray[np.floating],
    cov: NDArray[np.floating] | None = None,
    idxs: tuple[int, ...] | None = None,
) -> NDArray[np.floating]:
    """Compute local Gaussian total correlation in nats for ``(d, n_samples)`` data.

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

    Returns
    -------
    NDArray[np.floating]
        Pointwise total correlation of shape ``(1, n_samples)`` in nats.
    """
    c_arg = _f64_2d(cov) if cov is not None else None
    return _core.gaussian.local_total_correlation(
        _f64_2d(data), c_arg, list(idxs) if idxs is not None else None
    )


def total_correlation(
    cov: NDArray[np.floating], idxs: tuple[int, ...] | None = None
) -> float:
    """Compute Gaussian total correlation in nats from a ``(d, d)`` covariance matrix.

    Parameters
    ----------
    cov : NDArray[np.floating]
        Covariance or correlation matrix of shape ``(d, d)``.
    idxs : tuple[int, ...] or None, optional
        Variable indices to include. Uses all variables when ``None``.
        Default is ``None``.

    Returns
    -------
    float
        Total correlation in nats. Returns ``0.0`` if one or fewer variables
        are selected.
    """
    return _core.gaussian.total_correlation(
        _f64_2d(cov), list(idxs) if idxs is not None else None
    )


def local_delta_k(
    k: int,
    data: NDArray[np.floating],
    cov: NDArray[np.floating] | None = None,
    idxs: tuple[int, ...] | None = None,
) -> NDArray[np.floating]:
    """Compute local generalized ``k``-th order Gaussian interaction in nats for ``(d, n_samples)`` data.

    Parameters
    ----------
    k : int
        Order parameter in ``(n - k) * tc(X) - sum_i tc(X_{-i})``. Setting
        ``k=0`` gives S-information, ``k=1`` gives dual total correlation,
        and ``k=2`` gives negative O-information.
    data : NDArray[np.floating]
        Data array of shape ``(d, n_samples)``.
    cov : NDArray[np.floating] or None, optional
        Covariance matrix of shape ``(d, d)``, or ``None`` to estimate
        population covariance from ``data``. Default is ``None``.
    idxs : tuple[int, ...] or None, optional
        Variable indices to include. Uses all variables when ``None``.
        Default is ``None``.

    Returns
    -------
    NDArray[np.floating]
        Pointwise ``delta_k`` values of shape ``(1, n_samples)`` in nats.

    Notes
    -----
    Constant channels stay fixed. For singular models the limit follows
    the convention in ``delta_k``. When fitting a model, the observations
    can resolve directions lost in a rounded covariance matrix.
    """
    c_arg = _f64_2d(cov) if cov is not None else None
    return _core.gaussian.local_delta_k(
        k, _f64_2d(data), c_arg, list(idxs) if idxs is not None else None
    )


def delta_k(
    k: int, cov: NDArray[np.floating], idxs: tuple[int, ...] | None = None
) -> float:
    """Compute generalized ``k``-th order Gaussian interaction in nats from a ``(d, d)`` covariance matrix.

    Parameters
    ----------
    k : int
        Order parameter in ``(n - k) * TC(X) - sum_i TC(X_{-i})``. Setting
        ``k=0`` gives S-information, ``k=1`` gives dual total correlation,
        and ``k=2`` gives negative O-information.
    cov : NDArray[np.floating]
        Covariance matrix of shape ``(d, d)``.
    idxs : tuple[int, ...] or None, optional
        Variable indices to include. Uses all variables when ``None``.
        Default is ``None``.

    Returns
    -------
    float
        Expected ``delta_k`` value in nats.

    Notes
    -----
    Constant channels stay fixed. On the remaining channels we consider
    adding a fixed positive definite covariance multiplied by a scalar
    that tends to zero from above. A common limit may be finite or
    infinite. The result is NaN when the limit depends on the perturbation
    or the available precision cannot resolve the rank.
    """
    return _core.gaussian.delta_k(
        k, _f64_2d(cov), list(idxs) if idxs is not None else None
    )


def local_s_information(
    data: NDArray[np.floating],
    cov: NDArray[np.floating] | None = None,
    idxs: tuple[int, ...] | None = None,
) -> NDArray[np.floating]:
    """Compute local Gaussian S-information in nats for ``(d, n_samples)`` data.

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

    Returns
    -------
    NDArray[np.floating]
        Pointwise S-information of shape ``(1, n_samples)`` in nats.
    """
    c_arg = _f64_2d(cov) if cov is not None else None
    return _core.gaussian.local_s_information(
        _f64_2d(data), c_arg, list(idxs) if idxs is not None else None
    )


def s_information(
    cov: NDArray[np.floating], idxs: tuple[int, ...] | None = None
) -> float:
    """Compute Gaussian S-information in nats from a ``(d, d)`` covariance matrix.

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
        S-information (total correlation plus dual total correlation) in nats.
    """
    return _core.gaussian.s_information(
        _f64_2d(cov), list(idxs) if idxs is not None else None
    )


def local_dual_total_correlation(
    data: NDArray[np.floating],
    cov: NDArray[np.floating] | None = None,
    idxs: tuple[int, ...] | None = None,
) -> NDArray[np.floating]:
    """Compute local Gaussian dual total correlation in nats for ``(d, n_samples)`` data.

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

    Returns
    -------
    NDArray[np.floating]
        Pointwise dual total correlation of shape ``(1, n_samples)`` in nats.
    """
    c_arg = _f64_2d(cov) if cov is not None else None
    return _core.gaussian.local_dual_total_correlation(
        _f64_2d(data), c_arg, list(idxs) if idxs is not None else None
    )


def dual_total_correlation(
    cov: NDArray[np.floating], idxs: tuple[int, ...] | None = None
) -> float:
    """Compute Gaussian dual total correlation in nats from a ``(d, d)`` covariance matrix.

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
        Dual total correlation (binding information) in nats.
    """
    return _core.gaussian.dual_total_correlation(
        _f64_2d(cov), list(idxs) if idxs is not None else None
    )


def local_o_information(
    data: NDArray[np.floating],
    cov: NDArray[np.floating] | None = None,
    idxs: tuple[int, ...] | None = None,
) -> NDArray[np.floating]:
    """Compute local Gaussian O-information in nats for ``(d, n_samples)`` data.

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

    Returns
    -------
    NDArray[np.floating]
        Pointwise O-information of shape ``(1, n_samples)`` in nats. Positive
        values indicate redundancy dominance, and negative values indicate
        synergy dominance.

    Notes
    -----
    For singular covariances, constant channels stay fixed. For example,
    the O-information of two copies of a variable and a constant is zero.
    See ``delta_k`` for the limit convention.
    """
    c_arg = _f64_2d(cov) if cov is not None else None
    return _core.gaussian.local_o_information(
        _f64_2d(data), c_arg, list(idxs) if idxs is not None else None
    )


def o_information(
    cov: NDArray[np.floating], idxs: tuple[int, ...] | None = None
) -> float:
    """Compute Gaussian O-information in nats from a ``(d, d)`` covariance matrix.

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
        O-information (total correlation minus dual total correlation) in
        nats. Positive values indicate redundancy dominance, and negative
        values indicate synergy dominance.

    Notes
    -----
    For singular covariances, constant channels stay fixed. For example,
    the O-information of two copies of a variable and a constant is zero.
    See ``delta_k`` for the limit convention.
    """
    return _core.gaussian.o_information(
        _f64_2d(cov), list(idxs) if idxs is not None else None
    )


def tse_complexity(
    num_samples: int, cov: NDArray[np.floating], seed: int = 0
) -> float:
    """Compute Gaussian Tononi-Sporns-Edelman complexity in nats from a ``(d, d)`` covariance matrix.

    Parameters
    ----------
    num_samples : int
        Maximum number of random subsets drawn per subset size ``k`` when
        ``binom(d, k)`` exceeds ``num_samples``. Enumerates all subsets
        exactly when ``binom(d, k) <= num_samples``.
    cov : NDArray[np.floating]
        Covariance matrix of shape ``(d, d)``.
    seed : int, optional
        Random seed used when sampling subsets. Default is ``0``.

    Returns
    -------
    float
        Tononi-Sporns-Edelman complexity in nats.
    """
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")
    return _core.gaussian.tse_complexity(num_samples, _f64_2d(cov), seed)


def description_complexity(
    cov: NDArray[np.floating], idxs: tuple[int, ...] | None = None
) -> float:
    """Compute Gaussian description complexity in nats from a ``(d, d)`` covariance matrix.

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
        Description complexity (dual total correlation divided by the number
        of selected variables) in nats.
    """
    return _core.gaussian.description_complexity(
        _f64_2d(cov), list(idxs) if idxs is not None else None
    )


def local_description_complexity(
    data: NDArray[np.floating],
    cov: NDArray[np.floating] | None = None,
    idxs: tuple[int, ...] | None = None,
) -> NDArray[np.floating]:
    """Compute local Gaussian description complexity in nats for ``(d, n_samples)`` data.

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

    Returns
    -------
    NDArray[np.floating]
        Pointwise description complexity of shape ``(1, n_samples)`` in nats.
    """
    c_arg = _f64_2d(cov) if cov is not None else None
    return _core.gaussian.local_description_complexity(
        _f64_2d(data), c_arg, list(idxs) if idxs is not None else None
    )


def local_co_information(
    data: NDArray[np.floating],
    cov: NDArray[np.floating] | None = None,
    idxs: tuple[int, ...] | None = None,
) -> NDArray[np.floating]:
    """Compute local Gaussian co-information in nats for ``(d, n_samples)`` data.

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

    Returns
    -------
    NDArray[np.floating]
        Pointwise co-information of shape ``(1, n_samples)`` in nats, equal
        to pointwise mutual information for two variables.
    """
    c_arg = _f64_2d(cov) if cov is not None else None
    return _core.gaussian.local_co_information(
        _f64_2d(data), c_arg, list(idxs) if idxs is not None else None
    )


def co_information(
    cov: NDArray[np.floating], idxs: tuple[int, ...] | None = None
) -> float:
    """Compute Gaussian co-information in nats from a ``(d, d)`` covariance matrix.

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
        Co-information in nats, equal to mutual information for two variables.
    """
    return _core.gaussian.co_information(
        _f64_2d(cov), list(idxs) if idxs is not None else None
    )


def connected_information(
    cov: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    maximum_order: int = -1,
) -> list[float]:
    """Compute the Gaussian connected information profile in nats from a ``(d, d)`` covariance matrix.

    Parameters
    ----------
    cov : NDArray[np.floating]
        Covariance matrix of shape ``(d, d)``.
    idxs : tuple[int, ...] or None, optional
        Variable indices to include. Uses all variables when ``None``.
        Default is ``None``.
    maximum_order : int, optional
        Highest interaction order in ``2..n`` where ``n`` is the number of
        selected variables, or ``-1`` to evaluate up to order ``n``.
        Default is ``-1``.

    Returns
    -------
    list[float]
        Connected information values in nats for orders ``2`` through
        ``maximum_order``. For Gaussian distributions, order ``2`` equals
        total correlation and higher orders equal ``0.0``.
    """
    max_ord = None if maximum_order == -1 else maximum_order
    return _core.gaussian.connected_information(
        _f64_2d(cov), list(idxs) if idxs is not None else None, max_ord
    )
