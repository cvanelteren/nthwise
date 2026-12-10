from __future__ import annotations

from typing import Any
from .. import _core
from ._codec import encode_dist, encode_dist_pair, decode_state

DiscreteDist = dict[tuple[Any, ...], float]


def shannon_entropy(joint_distribution: DiscreteDist) -> tuple[dict, float]:
    states, probs, dec = encode_dist(joint_distribution)
    raw_ptw, avg = _core.discrete.shannon_entropy(states, probs)
    ptw = {decode_state(s, dec): v for s, v in raw_ptw}
    return ptw, avg


def conditional_entropy(
    idxs_x: tuple[int, ...], idxs_y: tuple[int, ...], joint_distribution: DiscreteDist
) -> tuple[dict, float]:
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
    assert set(prior_distribution.keys()).issuperset(
        set(posterior_distribution.keys())
    ), "The support set of the prior must be a superset of the posterior"
    sp, pp, sq, pq, dec = encode_dist_pair(posterior_distribution, prior_distribution)
    raw_ptw, avg = _core.discrete.kullback_leibler_divergence(sp, pp, sq, pq)
    ptw = {decode_state(s, dec): v for s, v in raw_ptw}
    return ptw, avg
