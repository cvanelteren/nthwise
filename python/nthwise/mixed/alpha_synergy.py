"""Alpha-synergy and partial information spectra in nats for mixed discrete and continuous data."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from .. import _core
from .utils import _check_mixed


def alpha_synergistic_entropy(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    alpha: int,
    idxs: tuple[int, ...] | None = None,
    num_samples: int = -1,
    definition: str = "min",
    continuous_estimator: str = "gaussian",
    k: int = 5,
    seed: int = 0,
) -> tuple[NDArray[np.floating], float]:
    """Compute alpha-synergistic entropy in nats on `(n_d, n_samples)` discrete and `(n_c, n_samples)` continuous data.

    Parameters
    ----------
    discrete_vars : NDArray[np.integer]
        Discrete variables of shape `(n_d, n_samples)`.
    continuous_vars : NDArray[np.floating]
        Continuous variables of shape `(n_c, n_samples)`.
    alpha : int
        Synergy order in `1..n_vars`, where `n_vars` is `len(idxs)` or
        `n_d + n_c`.
    idxs : tuple[int, ...] or None, default=None
        Unified indices of variables to include (`0..n_d-1` discrete,
        `n_d..n_d+n_c-1` continuous). Defaults to all variables.
    num_samples : int, default=-1
        Number of random subsets of size `alpha` to draw. Set `-1` to evaluate
        all combinations.
    definition : str, default="min"
        Aggregation rule across subsets of size `alpha`: `"min"`, `"max"`, or
        `"avg"`.
    continuous_estimator : str, default="gaussian"
        Estimator for continuous densities: `"gaussian"`, `"knn"`, or
        `"neural"`.
    k : int, default=5
        Number of nearest neighbors when `continuous_estimator="knn"`.
    seed : int, default=0
        Random seed for subset sampling when `num_samples > 0`.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise alpha-synergistic entropy of shape `(1, n_samples)` in nats.
    avg : float
        Average alpha-synergistic entropy in nats.
    """
    assert definition in {"min", "max", "avg"}
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    ns = None if num_samples == -1 else num_samples
    return _core.mixed.alpha_synergistic_entropy(
        d,
        c,
        list(idxs) if idxs is not None else None,
        int(alpha),
        ns,
        definition,
        continuous_estimator,
        int(k),
        int(seed),
    )


def partial_entropy_spectra(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    num_samples: int = -1,
    definition: str = "min",
    continuous_estimator: str = "gaussian",
    k: int = 5,
    seed: int = 0,
) -> tuple[NDArray[np.floating], list[float]]:
    """Compute partial entropy spectra across orders `1..n_vars` in nats on mixed `(n_d, n_samples)` and `(n_c, n_samples)` data.

    Parameters
    ----------
    discrete_vars : NDArray[np.integer]
        Discrete variables of shape `(n_d, n_samples)`.
    continuous_vars : NDArray[np.floating]
        Continuous variables of shape `(n_c, n_samples)`.
    idxs : tuple[int, ...] or None, default=None
        Unified indices of variables to include (`0..n_d-1` discrete,
        `n_d..n_d+n_c-1` continuous). Defaults to all variables.
    num_samples : int, default=-1
        Number of random subsets sampled per order. Set `-1` to evaluate all
        combinations.
    definition : str, default="min"
        Aggregation rule across subsets: `"min"`, `"max"`, or `"avg"`.
    continuous_estimator : str, default="gaussian"
        Estimator for continuous densities: `"gaussian"`, `"knn"`, or
        `"neural"`.
    k : int, default=5
        Number of nearest neighbors when `continuous_estimator="knn"`.
    seed : int, default=0
        Random seed for subset sampling when `num_samples > 0`.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise partial entropy spectra of shape `(n_vars, n_samples)` in
        nats.
    avg : list[float]
        Average partial entropy spectrum of length `n_vars` in nats.
    """
    assert definition in {"min", "max", "avg"}
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    ns = None if num_samples == -1 else num_samples
    return _core.mixed.partial_entropy_spectra(
        d,
        c,
        list(idxs) if idxs is not None else None,
        ns,
        definition,
        continuous_estimator,
        int(k),
        int(seed),
    )


def partial_kullback_leibler_spectra(
    discrete_posterior: NDArray[np.integer],
    continuous_posterior: NDArray[np.floating],
    discrete_prior: NDArray[np.integer],
    continuous_prior: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    num_samples: int = -1,
    definition: str = "min",
    continuous_estimator: str = "gaussian",
    k: int = 5,
    seed: int = 0,
) -> tuple[NDArray[np.floating], list[float]]:
    """Compute partial KL divergence spectra across orders `1..n_vars` in nats on mixed data.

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
    idxs : tuple[int, ...] or None, default=None
        Unified indices of variables to include (`0..n_d-1` discrete,
        `n_d..n_d+n_c-1` continuous). Defaults to all variables.
    num_samples : int, default=-1
        Number of random subsets sampled per order. Set `-1` to evaluate all
        combinations.
    definition : str, default="min"
        Aggregation rule across subsets: `"min"`, `"max"`, or `"avg"`.
    continuous_estimator : str, default="gaussian"
        Estimator for continuous densities: `"gaussian"`, `"knn"`, or
        `"neural"`.
    k : int, default=5
        Number of nearest neighbors when `continuous_estimator="knn"`.
    seed : int, default=0
        Random seed for subset sampling when `num_samples > 0`.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise partial KL spectra evaluated on posterior samples, shape
        `(n_vars, n_post)`, in nats.
    avg : list[float]
        Average partial KL spectrum of length `n_vars` in nats.
    """
    assert definition in {"min", "max", "avg"}
    dp, cp = _check_mixed(
        discrete_posterior, continuous_posterior, continuous_estimator
    )
    dq, cq = _check_mixed(discrete_prior, continuous_prior, continuous_estimator)
    ns = None if num_samples == -1 else num_samples
    return _core.mixed.partial_kullback_leibler_spectra(
        dp,
        cp,
        dq,
        cq,
        list(idxs) if idxs is not None else None,
        ns,
        definition,
        continuous_estimator,
        int(k),
        int(seed),
    )


def partial_total_correlation_spectra(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    num_samples: int = -1,
    definition: str = "min",
    continuous_estimator: str = "gaussian",
    k: int = 5,
    seed: int = 0,
) -> tuple[NDArray[np.floating], list[float]]:
    """Compute partial total correlation spectra across orders `1..n_vars` in nats on mixed data.

    Compares the joint mixed distribution against the product of its marginals
    over `(n_d, n_samples)` discrete and `(n_c, n_samples)` continuous arrays.

    Parameters
    ----------
    discrete_vars : NDArray[np.integer]
        Discrete variables of shape `(n_d, n_samples)`.
    continuous_vars : NDArray[np.floating]
        Continuous variables of shape `(n_c, n_samples)`.
    idxs : tuple[int, ...] or None, default=None
        Unified indices of variables to include (`0..n_d-1` discrete,
        `n_d..n_d+n_c-1` continuous). Defaults to all variables.
    num_samples : int, default=-1
        Number of random subsets sampled per order. Set `-1` to evaluate all
        combinations.
    definition : str, default="min"
        Aggregation rule across subsets: `"min"`, `"max"`, or `"avg"`.
    continuous_estimator : str, default="gaussian"
        Estimator for continuous densities: `"gaussian"`, `"knn"`, or
        `"neural"`.
    k : int, default=5
        Number of nearest neighbors when `continuous_estimator="knn"`.
    seed : int, default=0
        Random seed for subset sampling when `num_samples > 0`.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise partial total correlation spectra of shape
        `(n_vars, n_samples)` in nats.
    avg : list[float]
        Average partial total correlation spectrum of length `n_vars` in nats.
    """
    assert definition in {"min", "max", "avg"}
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    ns = None if num_samples == -1 else num_samples
    return _core.mixed.partial_total_correlation_spectra(
        d,
        c,
        list(idxs) if idxs is not None else None,
        ns,
        definition,
        continuous_estimator,
        int(k),
        int(seed),
    )


def partial_information_spectra(
    inputs: tuple[int, ...],
    target: tuple[int, ...],
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    num_samples: int = -1,
    definition: str = "min",
    continuous_estimator: str = "gaussian",
    k: int = 5,
    seed: int = 0,
) -> tuple[NDArray[np.floating], list[float]]:
    """Compute partial mutual information spectra across orders `1..len(inputs)` in nats on mixed data.

    Takes the difference between unconditional and target-conditioned partial
    entropy spectra on `(n_d, n_samples)` and `(n_c, n_samples)` arrays.

    Parameters
    ----------
    inputs : tuple[int, ...]
        Unified indices of source variables (`0..n_d-1` discrete,
        `n_d..n_d+n_c-1` continuous).
    target : tuple[int, ...]
        Unified indices of target variables.
    discrete_vars : NDArray[np.integer]
        Discrete variables of shape `(n_d, n_samples)`.
    continuous_vars : NDArray[np.floating]
        Continuous variables of shape `(n_c, n_samples)`.
    num_samples : int, default=-1
        Number of random subsets sampled per order. Set `-1` to evaluate all
        combinations.
    definition : str, default="min"
        Aggregation rule across subsets: `"min"`, `"max"`, or `"avg"`.
    continuous_estimator : str, default="gaussian"
        Estimator for continuous densities: `"gaussian"`, `"knn"`, or
        `"neural"`.
    k : int, default=5
        Number of nearest neighbors when `continuous_estimator="knn"`.
    seed : int, default=0
        Random seed for subset sampling when `num_samples > 0`.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise partial information spectra of shape
        `(len(inputs), n_samples)` in nats.
    avg : list[float]
        Average partial information spectrum of length `len(inputs)` in nats.
    """
    assert definition in {"min", "max", "avg"}
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    ns = None if num_samples == -1 else num_samples
    return _core.mixed.partial_information_spectra(
        list(inputs),
        list(target),
        d,
        c,
        ns,
        definition,
        continuous_estimator,
        int(k),
        int(seed),
    )
