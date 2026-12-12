"""Exact higher-order multivariate mutual information measures in bits."""

from __future__ import annotations

from typing import Any
from .. import _core
from ._codec import encode_dist, decode_state

DiscreteDist = dict[tuple[Any, ...], float]


def total_correlation(joint_distribution: DiscreteDist) -> tuple[dict, float]:
    """Compute pointwise and expected total correlation of a discrete distribution in bits.

    Parameters
    ----------
    joint_distribution : dict of tuple to float
        Joint probability distribution mapping state tuples to probabilities.

    Returns
    -------
    ptw : dict of tuple to float
        Mapping from each state with positive probability to local total correlation in bits.
    avg : float
        Expected total correlation in bits.
    """
    states, probs, dec = encode_dist(joint_distribution)
    raw_ptw, avg = _core.discrete.total_correlation(states, probs)
    return {decode_state(s, dec): v for s, v in raw_ptw}, avg


def delta_k(k: int, joint_distribution: DiscreteDist) -> tuple[dict, float]:
    """Compute pointwise and expected generalized delta-k measure in bits.

    Evaluates `(N - k) * TC(X) - sum_i TC(X^{-i})`. This yields S-information
    at `k=0`, dual total correlation at `k=1`, and negative O-information at `k=2`.

    Parameters
    ----------
    k : int
        Order parameter in `(N - k) * TC(X) - sum_i TC(X^{-i})`.
    joint_distribution : dict of tuple to float
        Joint probability distribution mapping state tuples to probabilities.

    Returns
    -------
    ptw : dict of tuple to float
        Mapping from each joint state to its local delta-k value in bits.
    avg : float
        Expected delta-k value in bits.
    """
    states, probs, dec = encode_dist(joint_distribution)
    raw_ptw, avg = _core.discrete.delta_k(k, states, probs)
    return {decode_state(s, dec): v for s, v in raw_ptw}, avg


def s_information(joint_distribution: DiscreteDist) -> tuple[dict, float]:
    """Compute pointwise and expected S-information of a discrete distribution in bits.

    Parameters
    ----------
    joint_distribution : dict of tuple to float
        Joint probability distribution mapping state tuples to probabilities.

    Returns
    -------
    ptw : dict of tuple to float
        Mapping from each joint state to local S-information in bits.
    avg : float
        Expected S-information in bits.
    """
    states, probs, dec = encode_dist(joint_distribution)
    raw_ptw, avg = _core.discrete.s_information(states, probs)
    return {decode_state(s, dec): v for s, v in raw_ptw}, avg


def dual_total_correlation(joint_distribution: DiscreteDist) -> tuple[dict, float]:
    """Compute pointwise and expected dual total correlation in bits.

    Parameters
    ----------
    joint_distribution : dict of tuple to float
        Joint probability distribution mapping state tuples to probabilities.

    Returns
    -------
    ptw : dict of tuple to float
        Mapping from each joint state to local dual total correlation in bits.
    avg : float
        Expected dual total correlation in bits.
    """
    states, probs, dec = encode_dist(joint_distribution)
    raw_ptw, avg = _core.discrete.dual_total_correlation(states, probs)
    return {decode_state(s, dec): v for s, v in raw_ptw}, avg


def o_information(joint_distribution: DiscreteDist) -> tuple[dict, float]:
    """Compute pointwise and expected O-information of a discrete distribution in bits.

    Positive values indicate redundancy dominance and negative values indicate
    synergy dominance.

    Parameters
    ----------
    joint_distribution : dict of tuple to float
        Joint probability distribution mapping state tuples to probabilities.

    Returns
    -------
    ptw : dict of tuple to float
        Mapping from each joint state to local O-information in bits.
    avg : float
        Expected O-information in bits.
    """
    states, probs, dec = encode_dist(joint_distribution)
    raw_ptw, avg = _core.discrete.o_information(states, probs)
    return {decode_state(s, dec): v for s, v in raw_ptw}, avg


def co_information(joint_distribution: DiscreteDist) -> tuple[dict, float]:
    """Compute pointwise and expected co-information of a discrete distribution in bits.

    Parameters
    ----------
    joint_distribution : dict of tuple to float
        Joint probability distribution mapping state tuples to probabilities.

    Returns
    -------
    ptw : dict of tuple to float
        Mapping from each state with positive probability to local co-information in bits.
    avg : float
        Expected co-information in bits.
    """
    states, probs, dec = encode_dist(joint_distribution)
    raw_ptw, avg = _core.discrete.co_information(states, probs)
    return {decode_state(s, dec): v for s, v in raw_ptw}, avg


def tse_complexity(
    joint_distribution: DiscreteDist, num_samples: int, seed: int = 0
) -> float:
    """Compute Tononi-Sporns-Edelman (TSE) complexity of a discrete distribution in bits.

    Parameters
    ----------
    joint_distribution : dict of tuple to float
        Joint probability distribution mapping state tuples to probabilities.
    num_samples : int
        Maximum number of variable subsets to sample at each subset size `k`.
        Evaluates all subsets exhaustively whenever `binom(n, k) <= num_samples`.
    seed : int, default=0
        Random seed used when sampling subsets.

    Returns
    -------
    float
        TSE complexity in bits.
    """
    states, probs, _ = encode_dist(joint_distribution)
    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")
    return _core.discrete.tse_complexity(states, probs, num_samples, seed)


def description_complexity(joint_distribution: DiscreteDist) -> tuple[dict, float]:
    """Compute pointwise and expected description complexity in bits.

    Equals dual total correlation divided by the number of variables.

    Parameters
    ----------
    joint_distribution : dict of tuple to float
        Joint probability distribution mapping state tuples to probabilities.

    Returns
    -------
    ptw : dict of tuple to float
        Mapping from each joint state to local description complexity in bits.
    avg : float
        Expected description complexity in bits.
    """
    states, probs, dec = encode_dist(joint_distribution)
    raw_ptw, avg = _core.discrete.description_complexity(states, probs)
    return {decode_state(s, dec): v for s, v in raw_ptw}, avg


def connected_information(
    joint_distribution: DiscreteDist, maximum_order: int = -1
) -> list[float]:
    """Compute the connected information profile across interaction orders in bits.

    Fits constrained maximum-entropy distributions for orders `1` through
    `maximum_order` and takes successive Shannon entropy differences.

    Parameters
    ----------
    joint_distribution : dict of tuple to float
        Joint probability distribution mapping state tuples to probabilities.
    maximum_order : int, default=-1
        Highest marginal order to evaluate. Defaults to the total number of
        variables when `-1`.

    Returns
    -------
    list of float
        Connected information values in bits for orders `2` through `maximum_order`.
    """
    states, probs, _ = encode_dist(joint_distribution)
    max_ord = None if maximum_order == -1 else maximum_order
    return _core.discrete.connected_information(states, probs, max_ord)
