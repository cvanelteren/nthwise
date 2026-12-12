"""Shannon information measures in nats for mixed discrete and continuous data."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from .. import _core
from .utils import _check_mixed


def shannon_entropy(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> tuple[NDArray[np.floating], float]:
    """Compute joint mixed Shannon entropy `H(D, C)` in nats on `(n_d, n_samples)` and `(n_c, n_samples)` data.

    Evaluates `H(D, C) = H(D) + H(C | D)` by conditioning the continuous
    estimator on each unique discrete joint state.

    Parameters
    ----------
    discrete_vars : NDArray[np.integer]
        Discrete variables of shape `(n_d, n_samples)`. A 1D array of shape
        `(n_samples,)` maps to `(1, n_samples)`.
    continuous_vars : NDArray[np.floating]
        Continuous variables of shape `(n_c, n_samples)`. A 1D array of shape
        `(n_samples,)` maps to `(1, n_samples)`.
    continuous_estimator : str, default="gaussian"
        Choose `"gaussian"`, `"gaussian_mixture"`, `"knn"`, or `"neural"`.
    k : int, default=5
        Number of nearest neighbors when `continuous_estimator="knn"`.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise joint entropies of shape `(1, n_samples)` in nats.
    avg : float
        Average joint entropy in nats.
    """
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.shannon_entropy(d, c, continuous_estimator, int(k))


def conditional_entropy(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    conditional: str = "discrete",
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> tuple[NDArray[np.floating], float]:
    """Compute conditional mixed entropy in nats on `(n_d, n_samples)` and `(n_c, n_samples)` data.

    Computes `H(C | D)` when `conditional="discrete"` or `H(D | C)` when
    `conditional="continuous"`.

    Parameters
    ----------
    discrete_vars : NDArray[np.integer]
        Discrete variables of shape `(n_d, n_samples)`.
    continuous_vars : NDArray[np.floating]
        Continuous variables of shape `(n_c, n_samples)`.
    conditional : str, default="discrete"
        Conditioning variable type: `"discrete"` for `H(C | D)` or
        `"continuous"` for `H(D | C)`.
    continuous_estimator : str, default="gaussian"
        Choose `"gaussian"`, `"gaussian_mixture"`, `"knn"`, or `"neural"`.
    k : int, default=5
        Number of nearest neighbors when `continuous_estimator="knn"`.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise conditional entropies of shape `(1, n_samples)` in nats.
    avg : float
        Average conditional entropy in nats.
    """
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    assert conditional in {
        "discrete",
        "continuous",
    }, "Please specify whether the conditioning variable is discrete or continuous."
    return _core.mixed.conditional_entropy(
        d, c, conditional, continuous_estimator, int(k)
    )


def mutual_information(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> tuple[NDArray[np.floating], float]:
    """Compute mixed mutual information `I(D; C)` in nats on `(n_d, n_samples)` and `(n_c, n_samples)` data.

    Evaluates `I(D; C) = H(C) - H(C | D)`.
    The default Gaussian estimator fits a single Gaussian to the marginal
    of C. This approximation can exceed H(D) for separated classes.
    With `gaussian_mixture` the marginal is the probability-weighted mixture
    of the fitted class densities, evaluated at the observed samples.

    Parameters
    ----------
    discrete_vars : NDArray[np.integer]
        Discrete variables of shape `(n_d, n_samples)`.
    continuous_vars : NDArray[np.floating]
        Continuous variables of shape `(n_c, n_samples)`.
    continuous_estimator : str, default="gaussian"
        Choose `"gaussian"`, `"gaussian_mixture"`, `"knn"`, or `"neural"`.
    k : int, default=5
        Number of nearest neighbors when `continuous_estimator="knn"`.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise mutual information values of shape `(1, n_samples)` in nats.
    avg : float
        Average mutual information in nats.
    """
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.mutual_information(d, c, continuous_estimator, int(k))


def conditional_mutual_information(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    idxs_z: tuple[int, ...],
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> tuple[NDArray[np.floating], float]:
    """Compute conditional mutual information `I(X; Y | Z)` in nats over `(n_d, n_samples)` and `(n_c, n_samples)` data.

    Unified indices `0..n_d-1` address rows of `discrete_vars` and
    `n_d..n_d+n_c-1` address rows of `continuous_vars`.

    Parameters
    ----------
    idxs_x : tuple[int, ...]
        Unified variable indices for subset `X`.
    idxs_y : tuple[int, ...]
        Unified variable indices for subset `Y`.
    idxs_z : tuple[int, ...]
        Unified variable indices for conditioning subset `Z`.
    discrete_vars : NDArray[np.integer]
        Discrete variables of shape `(n_d, n_samples)`.
    continuous_vars : NDArray[np.floating]
        Continuous variables of shape `(n_c, n_samples)`.
    continuous_estimator : str, default="gaussian"
        Choose `"gaussian"`, `"gaussian_mixture"`, `"knn"`, or `"neural"`.
    k : int, default=5
        Number of nearest neighbors when `continuous_estimator="knn"`.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise conditional mutual information values of shape
        `(1, n_samples)` in nats.
    avg : float
        Average conditional mutual information in nats.
    """
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.conditional_mutual_information(
        list(idxs_x), list(idxs_y), list(idxs_z), d, c, continuous_estimator, int(k)
    )


def kullback_leibler_divergence(
    discrete_posterior: NDArray[np.integer],
    continuous_posterior: NDArray[np.floating],
    discrete_prior: NDArray[np.integer],
    continuous_prior: NDArray[np.floating],
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> tuple[NDArray[np.floating], float]:
    """Compute mixed Kullback-Leibler divergence `D_KL(P || Q)` in nats on `(n_d, n_samples)` and `(n_c, n_samples)` data.

    Evaluates `D_KL(P(D) || Q(D)) + E_{d ~ P(D)}[D_KL(P(C | D=d) || Q(C | D=d))]`.
    The discrete support of the prior must include every discrete state in the
    posterior.

    Parameters
    ----------
    discrete_posterior : NDArray[np.integer]
        Posterior discrete samples of shape `(n_d, n_post)`.
    continuous_posterior : NDArray[np.floating]
        Posterior continuous samples of shape `(n_c, n_post)`.
    discrete_prior : NDArray[np.integer]
        Prior discrete samples of shape `(n_d, n_prior)`.
    continuous_prior : NDArray[np.floating]
        Prior continuous samples of shape `(n_c, n_prior)`.
    continuous_estimator : str, default="gaussian"
        Choose `"gaussian"`, `"gaussian_mixture"`, `"knn"`, or `"neural"`.
    k : int, default=5
        Number of nearest neighbors when `continuous_estimator="knn"`.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise KL divergence values evaluated on posterior samples, shape
        `(1, n_post)`, in nats.
    avg : float
        Average KL divergence in nats.
    """
    dp, cp = _check_mixed(
        discrete_posterior, continuous_posterior, continuous_estimator
    )
    dq, cq = _check_mixed(discrete_prior, continuous_prior, continuous_estimator)
    return _core.mixed.kullback_leibler_divergence(
        dp, cp, dq, cq, continuous_estimator, int(k)
    )
