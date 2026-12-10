"""Alpha-synergistic entropy and partial information spectra in bits."""

from __future__ import annotations

from typing import Any
from .. import _core
from ._codec import encode_dist, encode_dist_pair, decode_state

DiscreteDist = dict[tuple[Any, ...], float]
AlphaSynDist = dict[tuple[Any, ...], float]
PartialSpectra = dict[tuple[Any, ...], list[float]]


def alpha_synergistic_entropy(
    joint_distribution: DiscreteDist,
    alpha: int,
    num_samples: int = -1,
    definition: str = "min",
    seed: int = 0,
) -> AlphaSynDist:
    """Compute pointwise alpha-synergistic entropy of a discrete distribution in bits.

    Parameters
    ----------
    joint_distribution : dict of tuple to float
        Joint probability distribution mapping state tuples to probabilities.
    alpha : int
        Subset size `alpha` for the conditional entropies `h(X_S | X_{-S})`.
    num_samples : int, default=-1
        Number of random subsets of size `alpha` to draw, or `-1` to evaluate
        every subset of size `alpha`.
    definition : {'min', 'max', 'avg'}, default='min'
        Aggregation rule applied across subsets of size `alpha`.
    seed : int, default=0
        Random seed used when `num_samples` is not `-1`.

    Returns
    -------
    dict of tuple to float
        Mapping from each joint state to its pointwise alpha-synergistic entropy in bits.
    """
    assert definition in {"min", "max", "avg"}
    states, probs, dec = encode_dist(joint_distribution)
    ns = None if num_samples == -1 else num_samples
    raw = _core.discrete.alpha_synergistic_entropy(
        states, probs, alpha, ns, definition, seed
    )
    return {decode_state(s, dec): v for s, v in raw}


def partial_entropy_spectra(
    joint_distribution: DiscreteDist,
    num_samples: int = -1,
    definition: str = "min",
    seed: int = 0,
) -> PartialSpectra:
    """Compute pointwise partial entropy spectra across all orders in bits.

    Parameters
    ----------
    joint_distribution : dict of tuple to float
        Joint probability distribution mapping state tuples to probabilities.
    num_samples : int, default=-1
        Number of random subsets to draw at each order, or `-1` for exact enumeration.
    definition : {'min', 'max', 'avg'}, default='min'
        Aggregation rule applied across subsets at each order.
    seed : int, default=0
        Base random seed used when `num_samples` is not `-1`.

    Returns
    -------
    dict of tuple to list of float
        Mapping from each joint state to a list of `n_vars` partial entropy terms
        in bits, ordered from `alpha = 1` to `alpha = n_vars`.
    """
    assert definition in {"min", "max", "avg"}
    states, probs, dec = encode_dist(joint_distribution)
    ns = None if num_samples == -1 else num_samples
    raw = _core.discrete.partial_entropy_spectra(states, probs, ns, definition, seed)
    return {decode_state(s, dec): vals for s, vals in raw}


def partial_kullback_leibler_spectra(
    posterior: DiscreteDist,
    prior: DiscreteDist,
    num_samples: int = -1,
    definition: str = "min",
    seed: int = 0,
) -> PartialSpectra:
    """Compute pointwise partial Kullback-Leibler divergence spectra in bits.

    Parameters
    ----------
    posterior : dict of tuple to float
        Posterior joint probability distribution `P`.
    prior : dict of tuple to float
        Prior joint probability distribution `Q` covering the support of `posterior`.
    num_samples : int, default=-1
        Number of random subsets to draw at each order, or `-1` for exact enumeration.
    definition : {'min', 'max', 'avg'}, default='min'
        Aggregation rule applied across subsets at each order.
    seed : int, default=0
        Base random seed used when `num_samples` is not `-1`.

    Returns
    -------
    dict of tuple to list of float
        Mapping from each state in `posterior` to a list of `n_vars` partial
        Kullback-Leibler divergence terms in bits.
    """
    assert definition in {"min", "max", "avg"}
    sp, pp, sq, pq, dec = encode_dist_pair(posterior, prior)
    ns = None if num_samples == -1 else num_samples
    raw = _core.discrete.partial_kullback_leibler_spectra(
        sp, pp, sq, pq, ns, definition, seed
    )
    return {decode_state(s, dec): vals for s, vals in raw}


def partial_total_correlation_spectra(
    joint_distribution: DiscreteDist,
    num_samples: int = -1,
    definition: str = "min",
    seed: int = 0,
) -> PartialSpectra:
    """Compute pointwise partial total correlation spectra in bits.

    Compares `joint_distribution` against the first-order maximum-entropy product
    of its univariate marginals.

    Parameters
    ----------
    joint_distribution : dict of tuple to float
        Joint probability distribution mapping state tuples to probabilities.
    num_samples : int, default=-1
        Number of random subsets to draw at each order, or `-1` for exact enumeration.
    definition : {'min', 'max', 'avg'}, default='min'
        Aggregation rule applied across subsets at each order.
    seed : int, default=0
        Base random seed used when `num_samples` is not `-1`.

    Returns
    -------
    dict of tuple to list of float
        Mapping from each joint state to a list of `n_vars` partial total
        correlation terms in bits.
    """
    assert definition in {"min", "max", "avg"}
    states, probs, dec = encode_dist(joint_distribution)
    ns = None if num_samples == -1 else num_samples
    raw = _core.discrete.partial_total_correlation_spectra(
        states, probs, ns, definition, seed
    )
    return {decode_state(s, dec): vals for s, vals in raw}


def partial_information_spectra(
    inputs: tuple[int, ...],
    target: tuple[int, ...],
    joint_distribution: DiscreteDist,
    num_samples: int = -1,
    definition: str = "min",
    seed: int = 0,
) -> list[float]:
    """Compute the expected partial information spectrum between inputs and target in bits.

    Parameters
    ----------
    inputs : tuple of int
        Variable indices for the input sources.
    target : tuple of int
        Variable indices for the target group.
    joint_distribution : dict of tuple to float
        Joint probability distribution mapping state tuples to probabilities.
    num_samples : int, default=-1
        Number of random subsets to draw at each order, or `-1` for exact enumeration.
    definition : {'min', 'max', 'avg'}, default='min'
        Aggregation rule applied across subsets at each order.
    seed : int, default=0
        Base random seed used when `num_samples` is not `-1`.

    Returns
    -------
    list of float
        Expected partial mutual information values in bits for orders `1`
        through `len(inputs)`.
    """
    assert definition in {"min", "max", "avg"}
    states, probs, _ = encode_dist(joint_distribution)
    ns = None if num_samples == -1 else num_samples
    return _core.discrete.partial_information_spectra(
        list(inputs), list(target), states, probs, ns, definition, seed
    )
