"""Exact Shannon entropy, mutual information, and divergence measures in bits."""

from __future__ import annotations

from typing import Any
from .. import _core
from ._codec import encode_dist, encode_dist_pair, decode_state

DiscreteDist = dict[tuple[Any, ...], float]


def shannon_entropy(joint_distribution: DiscreteDist) -> tuple[dict, float]:
    """Compute pointwise and expected Shannon entropy of a discrete distribution in bits.

    Parameters
    ----------
    joint_distribution : dict of tuple to float
        Joint probability distribution mapping state tuples to probabilities.

    Returns
    -------
    ptw : dict of tuple to float
        Local entropy `-log2(p(x))` in bits for each state with positive probability.
    avg : float
        Expected Shannon entropy in bits.
    """
    states, probs, dec = encode_dist(joint_distribution)
    raw_ptw, avg = _core.discrete.shannon_entropy(states, probs)
    ptw = {decode_state(s, dec): v for s, v in raw_ptw}
    return ptw, avg


def conditional_entropy(
    idxs_x: tuple[int, ...], idxs_y: tuple[int, ...], joint_distribution: DiscreteDist
) -> tuple[dict, float]:
    """Compute pointwise and expected conditional entropy H(X | Y) in bits.

    Parameters
    ----------
    idxs_x : tuple of int
        Variable indices for the target group `X`.
    idxs_y : tuple of int
        Variable indices for the conditioning group `Y`.
    joint_distribution : dict of tuple to float
        Joint probability distribution mapping state tuples to probabilities.

    Returns
    -------
    ptw : dict of tuple to float
        Mapping from `(state_x, state_y)` pairs to local conditional entropy in bits.
    avg : float
        Expected conditional entropy H(X | Y) in bits.
    """
    states, probs, dec = encode_dist(joint_distribution)
    ix = list(idxs_x)
    iy = list(idxs_y)
    raw_ptw, avg = _core.discrete.conditional_entropy(ix, iy, states, probs)
    ptw = {
        (decode_state(sx, dec, ix), decode_state(sy, dec, iy)): v
        for (sx, sy), v in raw_ptw
    }
    return ptw, avg


def mutual_information(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    joint_distribution: DiscreteDist,
) -> tuple[dict, float]:
    """Compute pointwise and expected mutual information between two variable groups in bits.

    Parameters
    ----------
    idxs_x : tuple of int
        Variable indices for the first group `X`.
    idxs_y : tuple of int
        Variable indices for the second group `Y`.
    joint_distribution : dict of tuple to float
        Joint probability distribution mapping state tuples to probabilities.

    Returns
    -------
    ptw : dict of tuple to float
        Mapping from `(state_x, state_y)` pairs to pointwise mutual information in bits.
    avg : float
        Expected mutual information in bits.
    """
    states, probs, dec = encode_dist(joint_distribution)
    ix = list(idxs_x)
    iy = list(idxs_y)
    raw_ptw, avg = _core.discrete.mutual_information(ix, iy, states, probs)
    ptw = {
        (decode_state(sx, dec, ix), decode_state(sy, dec, iy)): v
        for (sx, sy), v in raw_ptw
    }
    return ptw, avg


def conditional_mutual_information(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    idxs_z: tuple[int, ...],
    joint_distribution: DiscreteDist,
) -> tuple[dict, float]:
    """Compute pointwise and expected conditional mutual information in bits.

    Parameters
    ----------
    idxs_x : tuple of int
        Variable indices for the first group `X`.
    idxs_y : tuple of int
        Variable indices for the second group `Y`.
    idxs_z : tuple of int
        Variable indices for the conditioning group `Z`.
    joint_distribution : dict of tuple to float
        Joint probability distribution mapping state tuples to probabilities.

    Returns
    -------
    ptw : dict of tuple to float
        Mapping from `(state_x, state_y, state_z)` triples to pointwise conditional
        mutual information in bits.
    avg : float
        Expected conditional mutual information in bits.
    """
    states, probs, dec = encode_dist(joint_distribution)
    ix, iy, iz = list(idxs_x), list(idxs_y), list(idxs_z)
    raw_ptw, avg = _core.discrete.conditional_mutual_information(
        ix, iy, iz, states, probs
    )
    ptw = {
        (
            decode_state(sx, dec, ix),
            decode_state(sy, dec, iy),
            decode_state(sz, dec, iz),
        ): v
        for (sx, sy, sz), v in raw_ptw
    }
    return ptw, avg


def kullback_leibler_divergence(
    posterior_distribution: DiscreteDist, prior_distribution: DiscreteDist
) -> tuple[dict, float]:
    """Compute pointwise and expected Kullback-Leibler divergence from prior to posterior in bits.

    Parameters
    ----------
    posterior_distribution : dict of tuple to float
        Posterior distribution `P` mapping state tuples to probabilities.
    prior_distribution : dict of tuple to float
        Prior distribution `Q` whose support must be a superset of the posterior support.

    Returns
    -------
    ptw : dict of tuple to float
        Mapping from each posterior state with positive probability to `log2(p / q)` in bits.
    avg : float
        Expected Kullback-Leibler divergence `D_KL(P || Q)` in bits.
    """
    assert set(prior_distribution.keys()).issuperset(
        set(posterior_distribution.keys())
    ), "The support set of the prior must be a superset of the posterior"
    sp, pp, sq, pq, dec = encode_dist_pair(posterior_distribution, prior_distribution)
    raw_ptw, avg = _core.discrete.kullback_leibler_divergence(sp, pp, sq, pq)
    ptw = {decode_state(s, dec): v for s, v in raw_ptw}
    return ptw, avg
