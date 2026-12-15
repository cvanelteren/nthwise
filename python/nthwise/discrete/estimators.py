"""Finite-sample discrete probability and bias-corrected entropy estimators in nats."""

from __future__ import annotations

from math import fsum
from typing import Any, Callable, Sequence
import numpy as np

from .. import _core
from .._typing import NDArray
from ._codec import (
    _as_symbol,
    _encode_ordered_array,
    _fits_i64,
    _symbol_array,
    decode_state,
    encode_2d_array,
)


def _as_2d_observations(data: NDArray[Any]) -> np.ndarray:
    arr = _symbol_array(data)
    if arr.ndim != 2:
        raise ValueError("The data must be two-dimensional.")
    return arr

DiscreteDist = dict[tuple[Any, ...], float]


def _encode_alphabet(data, alphabet):
    """Encode the sample and any extra states without changing category labels."""
    enc, dec = encode_2d_array(data)
    if alphabet is None:
        return enc, dec, None
    try:
        states = [tuple(s) for s in alphabet]
    except TypeError as exc:
        raise ValueError("An alphabet must be a sequence of state tuples.") from exc
    if any(len(s) != enc.shape[0] for s in states):
        raise ValueError("Every alphabet state must have one symbol per variable.")
    if dec is None:
        if all(_fits_i64(v) for s in states for v in s):
            return enc, dec, states
        # Additional labels may have a different type, e.g. a missing category.
        enc, dec = encode_2d_array(np.asarray(data, dtype=object))
    maps = [{v: i for i, v in enumerate(labels)} for labels in dec]
    encoded = []
    for state in states:
        row = []
        for symbol, mapping, labels in zip(state, maps, dec):
            symbol = _as_symbol(symbol)
            if symbol not in mapping:
                mapping[symbol] = len(labels)
                labels.append(symbol)
            row.append(mapping[symbol])
        encoded.append(row)
    return enc, dec, encoded


def dirichlet_probabilities(
    data: NDArray[Any],
    prior: str | Sequence[float],
    alphabet: Sequence[Any] | None = None,
) -> DiscreteDist:
    """Estimate discrete joint probabilities using a Dirichlet prior.

    Parameters
    ----------
    data : ndarray of shape (n_vars, n_samples)
        Two-dimensional array of discrete non-floating observations.
    prior : {'mle', 'laplace', 'jeffreys', 'perks'} or Sequence of float
        Named Dirichlet pseudocount rule or a custom concentration vector with
        one entry per state. Entries follow the supplied alphabet or, when
        omitted, the lexicographic order of the observed states.
    alphabet : Sequence of tuple or None, default=None
        Optional full list of state tuples defining the state space. Uses only
        observed states when `None`.

    Returns
    -------
    dict of tuple to float
        Posterior mean probability distribution over all states with positive
        estimated probability.
    """
    if alphabet is None and not isinstance(prior, str):
        enc, dec = _encode_ordered_array(data)
        alpha_enc = None
    else:
        enc, dec, alpha_enc = _encode_alphabet(data, alphabet)
    if isinstance(prior, str):
        states, probs = _core.discrete.dirichlet_probabilities(
            enc, prior, None, alpha_enc
        )
    else:
        prior_vec = [float(x) for x in prior]
        states, probs = _core.discrete.dirichlet_probabilities(
            enc, None, prior_vec, alpha_enc
        )
    return {decode_state(s, dec): p for s, p in zip(states, probs)}


def plugin_probabilities(data: NDArray[Any]) -> DiscreteDist:
    """Estimate empirical maximum-likelihood joint probabilities from discrete samples.

    Parameters
    ----------
    data : ndarray of shape (n_vars, n_samples)
        Two-dimensional array of discrete non-floating observations.

    Returns
    -------
    dict of tuple to float
        Empirical probability distribution mapping each observed state tuple to
        its sample frequency.
    """
    return dirichlet_probabilities(data, prior="mle")


def miller_madow_entropy(data: NDArray[Any]) -> float:
    """Estimate Shannon entropy with the Miller-Madow bias correction in nats.

    Parameters
    ----------
    data : ndarray of shape (n_vars, n_samples)
        Two-dimensional array of discrete non-floating observations.

    Returns
    -------
    float
        Miller-Madow entropy estimate in nats.
    """
    enc, _ = encode_2d_array(data)
    return _core.discrete.miller_madow_entropy(enc)


def grassberger_entropy(data: NDArray[Any]) -> float:
    """Estimate entropy with Grassberger's fixed-sample digamma estimator.

    For fixed N use psi(N) - sum_i n_i psi(n_i) / N in nats, as specified
    in note [14] of physics/0307138. Equation (23) uses the Poisson limit.

    Parameters
    ----------
    data : ndarray of shape (n_vars, n_samples)
        Two-dimensional array of discrete non-floating observations.

    Returns
    -------
    float
        Grassberger entropy estimate in nats.
    """
    enc, _ = encode_2d_array(data)
    return _core.discrete.grassberger_entropy(enc)


def chao_shen_entropy(data: NDArray[Any]) -> float:
    """Estimate Shannon entropy with the Chao-Shen coverage-adjusted estimator in nats.

    Each term is divided by the probability of observing the state. If every
    observation is a singleton, use coverage 1/N as in R's entropy.ChaoShen.

    Parameters
    ----------
    data : ndarray of shape (n_vars, n_samples)
        Two-dimensional array of discrete non-floating observations.

    Returns
    -------
    float
        Chao-Shen entropy estimate in nats.
    """
    enc, _ = encode_2d_array(data)
    return _core.discrete.chao_shen_entropy(enc)


def dirichlet_entropy(
    data: NDArray[Any],
    alphabet: Sequence[Any] | None = None,
    alpha: float | None = None,
) -> float:
    """Estimate Bayes-optimal Shannon entropy under a symmetric Dirichlet prior in nats.

    Parameters
    ----------
    data : ndarray of shape (n_vars, n_samples)
        Two-dimensional array of discrete non-floating observations.
    alphabet : Sequence of tuple or None, default=None
        Optional full list of state tuples defining the state space. Uses only
        observed states when `None`.
    alpha : float or None, default=None
        Symmetric Dirichlet concentration parameter. Defaults to `1 / K`, where
        `K` is the number of states.

    Returns
    -------
    float
        Posterior mean Shannon entropy estimate in nats.
    """
    enc, _, alpha_enc = _encode_alphabet(data, alphabet)
    return _core.discrete.dirichlet_entropy(enc, alpha_enc, alpha)


def panzeri_treves_mutual_information(
    idxs_x: tuple[int, ...], idxs_y: tuple[int, ...], data: NDArray[Any]
) -> float:
    """Estimate mutual information with the Panzeri-Treves bias correction in nats.

    The first-order bias uses observed support sizes in Eq. (6). Structural
    zeros can make this correction negative.

    Parameters
    ----------
    idxs_x : tuple of int
        Row indices in `data` for the first variable group `X`.
    idxs_y : tuple of int
        Row indices in `data` for the second variable group `Y`.
    data : ndarray of shape (n_vars, n_samples)
        Two-dimensional array of discrete non-floating observations.

    Returns
    -------
    float
        Panzeri-Treves bias-corrected mutual information estimate in nats.
    """
    enc, _ = encode_2d_array(data)
    return _core.discrete.panzeri_treves_mutual_information(
        list(idxs_x), list(idxs_y), enc
    )


def mutual_information(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    data: NDArray[Any],
    estimator: Callable[..., float],
    **entropy_kwargs,
) -> float:
    """Estimate mutual information between two variable groups using an entropy estimator in nats.

    Parameters
    ----------
    idxs_x : tuple of int
        Row indices in `data` for the first variable group `X`.
    idxs_y : tuple of int
        Row indices in `data` for the second variable group `Y`.
    data : ndarray of shape (n_vars, n_samples)
        Two-dimensional array of discrete observations.
    estimator : Callable[..., float]
        Discrete entropy estimator taking a 2D array slice and returning a scalar
        entropy (in nats for the built-in estimators in this module).
    **entropy_kwargs : Any
        Extra keyword arguments forwarded to `estimator`.

    Returns
    -------
    float
        Estimated mutual information in the units of `estimator` (nats by default).
    """
    arr = _as_2d_observations(data)
    x, y = list(idxs_x), list(idxs_y)
    return fsum(
        (
            estimator(arr[x, :], **entropy_kwargs),
            estimator(arr[y, :], **entropy_kwargs),
            -estimator(arr[x + y, :], **entropy_kwargs),
        )
    )


def conditional_mutual_information(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    idxs_z: tuple[int, ...],
    data: NDArray[Any],
    estimator: Callable[..., float],
    **entropy_kwargs,
) -> float:
    """Estimate conditional mutual information using an entropy estimator in nats.

    Parameters
    ----------
    idxs_x : tuple of int
        Row indices in `data` for the first variable group `X`.
    idxs_y : tuple of int
        Row indices in `data` for the second variable group `Y`.
    idxs_z : tuple of int
        Row indices in `data` for the conditioning variable group `Z`.
    data : ndarray of shape (n_vars, n_samples)
        Two-dimensional array of discrete observations.
    estimator : Callable[..., float]
        Discrete entropy estimator taking a 2D array slice and returning a scalar
        entropy (in nats for the built-in estimators in this module).
    **entropy_kwargs : Any
        Extra keyword arguments forwarded to `estimator`.

    Returns
    -------
    float
        Estimated conditional mutual information in the units of `estimator`
        (nats by default).
    """
    arr = _as_2d_observations(data)
    x, y, z = list(idxs_x), list(idxs_y), list(idxs_z)
    return fsum(
        (
            estimator(arr[x + z, :], **entropy_kwargs),
            estimator(arr[y + z, :], **entropy_kwargs),
            -estimator(arr[z, :], **entropy_kwargs),
            -estimator(arr[x + y + z, :], **entropy_kwargs),
        )
    )


def total_correlation(
    idxs: tuple[int, ...],
    data: NDArray[Any],
    estimator: Callable[..., float],
    **entropy_kwargs,
) -> float:
    """Estimate total correlation across selected variables using an entropy estimator in nats.

    Parameters
    ----------
    idxs : tuple of int
        Row indices in `data` for the variables to evaluate.
    data : ndarray of shape (n_vars, n_samples)
        Two-dimensional array of discrete observations.
    estimator : Callable[..., float]
        Discrete entropy estimator taking a 2D array slice and returning a scalar
        entropy (in nats for the built-in estimators in this module).
    **entropy_kwargs : Any
        Extra keyword arguments forwarded to `estimator`.

    Returns
    -------
    float
        Estimated total correlation in the units of `estimator` (nats by default).
    """
    arr = _as_2d_observations(data)
    ids = list(idxs)
    marginals = [estimator(arr[[i], :], **entropy_kwargs) for i in ids]
    return fsum([*marginals, -estimator(arr[ids, :], **entropy_kwargs)])


def delta_k(
    k: int,
    idxs: tuple[int, ...],
    data: NDArray[Any],
    estimator: Callable[..., float],
    **entropy_kwargs,
) -> float:
    """Estimate the generalized delta-k measure using an entropy estimator in nats.

    Parameters
    ----------
    k : int
        Order parameter in `(N - k) * TC(X) - sum_i TC(X^{-i})`.
    idxs : tuple of int
        Row indices in `data` for the variables to evaluate.
    data : ndarray of shape (n_vars, n_samples)
        Two-dimensional array of discrete observations.
    estimator : Callable[..., float]
        Discrete entropy estimator taking a 2D array slice and returning a scalar
        entropy (in nats for the built-in estimators in this module).
    **entropy_kwargs : Any
        Extra keyword arguments forwarded to `estimator`.

    Returns
    -------
    float
        Estimated delta-k value in the units of `estimator` (nats by default).
    """
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)):
        raise TypeError("k must be an integer.")
    k = int(k)
    arr = _as_2d_observations(data)
    ids = list(idxs)
    marginals = [estimator(arr[[i], :], **entropy_kwargs) for i in ids]
    whole = fsum([*marginals, -estimator(arr[ids, :], **entropy_kwargs)])
    parts = []
    if len(ids) > 2:
        # Delete one position even when a coordinate occurs more than once.
        for pos in range(len(ids)):
            remaining = ids[:pos] + ids[pos + 1 :]
            joint = estimator(arr[remaining, :], **entropy_kwargs)
            parts.append(fsum([*marginals, -marginals[pos], -joint]))
    return (len(ids) - k) * whole - fsum(parts)


def s_information(
    idxs: tuple[int, ...],
    data: NDArray[Any],
    estimator: Callable[..., float],
    **entropy_kwargs,
) -> float:
    """Estimate S-information across selected variables using an entropy estimator in nats.

    Parameters
    ----------
    idxs : tuple of int
        Row indices in `data` for the variables to evaluate.
    data : ndarray of shape (n_vars, n_samples)
        Two-dimensional array of discrete observations.
    estimator : Callable[..., float]
        Discrete entropy estimator taking a 2D array slice and returning a scalar
        entropy (in nats for the built-in estimators in this module).
    **entropy_kwargs : Any
        Extra keyword arguments forwarded to `estimator`.

    Returns
    -------
    float
        Estimated S-information in the units of `estimator` (nats by default).
    """
    return delta_k(k=0, idxs=idxs, data=data, estimator=estimator, **entropy_kwargs)


def dual_total_correlation(
    idxs: tuple[int, ...],
    data: NDArray[Any],
    estimator: Callable[..., float],
    **entropy_kwargs,
) -> float:
    """Estimate dual total correlation across selected variables using an entropy estimator in nats.

    Parameters
    ----------
    idxs : tuple of int
        Row indices in `data` for the variables to evaluate.
    data : ndarray of shape (n_vars, n_samples)
        Two-dimensional array of discrete observations.
    estimator : Callable[..., float]
        Discrete entropy estimator taking a 2D array slice and returning a scalar
        entropy (in nats for the built-in estimators in this module).
    **entropy_kwargs : Any
        Extra keyword arguments forwarded to `estimator`.

    Returns
    -------
    float
        Estimated dual total correlation in the units of `estimator` (nats by default).
    """
    return delta_k(k=1, idxs=idxs, data=data, estimator=estimator, **entropy_kwargs)


def o_information(
    idxs: tuple[int, ...],
    data: NDArray[Any],
    estimator: Callable[..., float],
    **entropy_kwargs,
) -> float:
    """Estimate O-information across selected variables using an entropy estimator in nats.

    Parameters
    ----------
    idxs : tuple of int
        Row indices in `data` for the variables to evaluate.
    data : ndarray of shape (n_vars, n_samples)
        Two-dimensional array of discrete observations.
    estimator : Callable[..., float]
        Discrete entropy estimator taking a 2D array slice and returning a scalar
        entropy (in nats for the built-in estimators in this module).
    **entropy_kwargs : Any
        Extra keyword arguments forwarded to `estimator`.

    Returns
    -------
    float
        Estimated O-information in the units of `estimator` (nats by default).
    """
    return -delta_k(k=2, idxs=idxs, data=data, estimator=estimator, **entropy_kwargs)
