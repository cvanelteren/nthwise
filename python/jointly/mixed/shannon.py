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
    """
    Joint mixed entropy H(D, C) = H(D) + H(C | D) in nats.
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
    """
    Conditional mixed entropy H(C | D) (conditional='discrete') or
    H(D | C) (conditional='continuous') in nats.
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
    """
    Mutual information I(D; C) = H(C) - H(C | D) in nats.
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
    """
    Conditional mutual information I(X; Y | Z) over mixed joint indices, where
    indices 0..n_discrete-1 address discrete_vars and n_discrete..n_total-1
    address continuous_vars.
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
    """
    Mixed Kullback-Leibler divergence D_KL(P(D, C) || Q(D, C))
    = D_KL(P(D) || Q(D)) + E_{d ~ P(D)}[D_KL(P(C | D=d) || Q(C | D=d))] in nats.
    """
    dp, cp = _check_mixed(
        discrete_posterior, continuous_posterior, continuous_estimator
    )
    dq, cq = _check_mixed(discrete_prior, continuous_prior, continuous_estimator)
    return _core.mixed.kullback_leibler_divergence(
        dp, cp, dq, cq, continuous_estimator, int(k)
    )
