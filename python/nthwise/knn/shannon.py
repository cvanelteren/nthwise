"""Shannon information estimators in nats for continuous data with KNN methods."""

from __future__ import annotations

import numpy as np

from .. import _core
from .._typing import NDArray
from ..utils.utils import _f64_2d


def differential_entropy(
    data: NDArray[np.floating],
    k: int,
    idxs: tuple[int, ...] | None = None,
    p: float = np.inf,
    noise_level: float = 0.0,
    seed: int = 0,
) -> tuple[NDArray[np.floating], float]:
    """Estimate differential entropy in nats on data of shape (d, n_samples) with Kozachenko-Leonenko.

    Parameters
    ----------
    data : NDArray[np.floating]
        Continuous data array of shape ``(d, n_samples)``.
    k : int
        Number of nearest neighbors.
    idxs : tuple[int, ...] | None, default=None
        Row indices of variables to include. Uses all rows when ``None``.
    p : float, default=np.inf
        Minkowski p-norm for neighbor distances. Defaults to Chebyshev distance.
    noise_level : float, default=0.0
        Standard deviation of optional zero-mean Gaussian jitter added when positive.
    seed : int, default=0
        Random seed for the optional Gaussian jitter.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise differential entropy estimates in nats, of shape ``(1, n_samples)``.
    avg : float
        Mean differential entropy in nats across all samples.
    """
    return _core.knn.differential_entropy(
        _f64_2d(data),
        k,
        list(idxs) if idxs is not None else None,
        float(p),
        float(noise_level),
        seed,
    )


def conditional_entropy(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    k: int,
    data: NDArray[np.floating],
    p: float = np.inf,
) -> tuple[NDArray[np.floating], float]:
    """Estimate conditional differential entropy H(X | Y) in nats on data of shape (d, n_samples).

    Parameters
    ----------
    idxs_x : tuple[int, ...]
        Row indices of target variables ``X``.
    idxs_y : tuple[int, ...]
        Row indices of conditioning variables ``Y``.
    k : int
        Number of nearest neighbors in the joint ``(X, Y)`` space.
    data : NDArray[np.floating]
        Continuous data array of shape ``(d, n_samples)``.
    p : float, default=np.inf
        Minkowski norm within each variable group. Joint distances take the
        maximum of group distances. Defaults to Chebyshev distance.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise conditional entropy estimates in nats, of shape ``(1, n_samples)``.
    avg : float
        Mean conditional differential entropy in nats across all samples.
    """
    return _core.knn.conditional_entropy(
        list(idxs_x), list(idxs_y), k, _f64_2d(data), float(p)
    )


def mutual_information(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    k: int,
    data: NDArray[np.floating],
    algorithm: int = 1,
    p: float = np.inf,
) -> tuple[NDArray[np.floating], float]:
    """Estimate mutual information in nats on data of shape (d, n_samples) with KSG.

    If the k-th joint neighbor is at distance zero, the continuous
    density estimate is undefined and this function raises ``ValueError``.
    Check repeated observations and the measurement resolution.

    Parameters
    ----------
    idxs_x : tuple[int, ...]
        Row indices of the first variable group ``X``.
    idxs_y : tuple[int, ...]
        Row indices of the second variable group ``Y``.
    k : int
        Number of nearest neighbors for the KSG estimator.
    data : NDArray[np.floating]
        Continuous data array of shape ``(d, n_samples)``.
    algorithm : int, default=1
        KSG estimator variant: ``1`` for KSG-1 (shared radius) or ``2`` for KSG-2 (separate radii).
    p : float, default=np.inf
        Minkowski norm within each variable group. Joint distances take the
        maximum of group distances. Defaults to Chebyshev distance.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise mutual information estimates in nats, of shape ``(1, n_samples)``.
    avg : float
        Mean mutual information between ``X`` and ``Y`` in nats.
    """
    return _core.knn.mutual_information(
        list(idxs_x), list(idxs_y), k, _f64_2d(data), algorithm, float(p)
    )


def mutual_information_1(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    k: int,
    data: NDArray[np.floating],
    p: float = np.inf,
) -> tuple[NDArray[np.floating], float]:
    """Estimate mutual information in nats on data of shape (d, n_samples) with KSG-1.

    Parameters
    ----------
    idxs_x : tuple[int, ...]
        Row indices of the first variable group ``X``.
    idxs_y : tuple[int, ...]
        Row indices of the second variable group ``Y``.
    k : int
        Number of nearest neighbors in the joint Chebyshev space.
    data : NDArray[np.floating]
        Continuous data array of shape ``(d, n_samples)``.
    p : float, default=np.inf
        Minkowski norm within each variable group. Joint distances take the
        maximum of group distances. Defaults to Chebyshev distance.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise mutual information estimates in nats, of shape ``(1, n_samples)``.
    avg : float
        Mean mutual information between ``X`` and ``Y`` in nats.
    """
    return _core.knn.mutual_information(
        list(idxs_x), list(idxs_y), k, _f64_2d(data), 1, float(p)
    )


def mutual_information_2(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    k: int,
    data: NDArray[np.floating],
    p: float = np.inf,
) -> tuple[NDArray[np.floating], float]:
    """Estimate mutual information in nats on data of shape (d, n_samples) with KSG-2.

    Parameters
    ----------
    idxs_x : tuple[int, ...]
        Row indices of the first variable group ``X``.
    idxs_y : tuple[int, ...]
        Row indices of the second variable group ``Y``.
    k : int
        Number of nearest neighbors in the joint ``(X, Y)`` space.
    data : NDArray[np.floating]
        Continuous data array of shape ``(d, n_samples)``.
    p : float, default=np.inf
        Minkowski norm within each variable group. Joint distances take the
        maximum of group distances. Defaults to Chebyshev distance.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise mutual information estimates in nats, of shape ``(1, n_samples)``.
    avg : float
        Mean mutual information between ``X`` and ``Y`` in nats.
    """
    return _core.knn.mutual_information(
        list(idxs_x), list(idxs_y), k, _f64_2d(data), 2, float(p)
    )


def conditional_mutual_information(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    idxs_z: tuple[int, ...],
    k: int,
    data: NDArray[np.floating],
    p: float = np.inf,
) -> tuple[NDArray[np.floating], float]:
    """Estimate conditional mutual information I(X : Y | Z) in nats on data of shape (d, n_samples).

    Parameters
    ----------
    idxs_x : tuple[int, ...]
        Row indices of the first variable group ``X``.
    idxs_y : tuple[int, ...]
        Row indices of the second variable group ``Y``.
    idxs_z : tuple[int, ...]
        Row indices of the conditioning variable group ``Z``.
    k : int
        Number of nearest neighbors in the joint ``(X, Y, Z)`` space.
    data : NDArray[np.floating]
        Continuous data array of shape ``(d, n_samples)``.
    p : float, default=np.inf
        Minkowski norm within each variable group. Joint distances take the
        maximum of group distances. Defaults to Chebyshev distance.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise conditional mutual information estimates in nats, of shape ``(1, n_samples)``.
    avg : float
        Mean conditional mutual information in nats across all samples.
    """
    return _core.knn.conditional_mutual_information(
        list(idxs_x), list(idxs_y), list(idxs_z), k, _f64_2d(data), float(p)
    )


def kullback_leibler_divergence(
    posterior_data: NDArray[np.floating],
    prior_data: NDArray[np.floating],
    k: int,
    p: float = np.inf,
) -> tuple[NDArray[np.floating], float]:
    """Estimate Kullback-Leibler divergence D_KL(P || Q) in nats from two sample matrices of shape (d, n_samples).

    Parameters
    ----------
    posterior_data : NDArray[np.floating]
        Samples from the posterior distribution ``P`` of shape ``(d, n_posterior)``.
    prior_data : NDArray[np.floating]
        Samples from the prior distribution ``Q`` of shape ``(d, n_prior)``.
        Must match ``posterior_data`` in row count ``d``.
    k : int
        Number of nearest neighbors in both sample sets.
    p : float, default=np.inf
        Minkowski p-norm for neighbor distances. Defaults to Chebyshev distance.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise KL divergence estimates in nats for each posterior sample,
        of shape ``(n_posterior,)``.
    avg : float
        Mean KL divergence in nats across all posterior samples.
    """
    p_arr = _f64_2d(posterior_data)
    q_arr = _f64_2d(prior_data)
    return _core.knn.kullback_leibler_divergence(p_arr, q_arr, k, float(p))
