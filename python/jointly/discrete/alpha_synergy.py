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
    assert definition in {"min", "max", "avg"}
    states, probs, _ = encode_dist(joint_distribution)
    ns = None if num_samples == -1 else num_samples
    return _core.discrete.partial_information_spectra(
        list(inputs), list(target), states, probs, ns, definition, seed
    )
