from __future__ import annotations

from typing import Any
from .. import _core
from ._codec import encode_dist, decode_state

DiscreteDist = dict[tuple[Any, ...], float]


def total_correlation(joint_distribution: DiscreteDist) -> tuple[dict, float]:
    states, probs, dec = encode_dist(joint_distribution)
    raw_ptw, avg = _core.discrete.total_correlation(states, probs)
    return {decode_state(s, dec): v for s, v in raw_ptw}, avg


def delta_k(k: int, joint_distribution: DiscreteDist) -> tuple[dict, float]:
    states, probs, dec = encode_dist(joint_distribution)
    raw_ptw, avg = _core.discrete.delta_k(k, states, probs)
    return {decode_state(s, dec): v for s, v in raw_ptw}, avg


def s_information(joint_distribution: DiscreteDist) -> tuple[dict, float]:
    states, probs, dec = encode_dist(joint_distribution)
    raw_ptw, avg = _core.discrete.s_information(states, probs)
    return {decode_state(s, dec): v for s, v in raw_ptw}, avg


def dual_total_correlation(joint_distribution: DiscreteDist) -> tuple[dict, float]:
    states, probs, dec = encode_dist(joint_distribution)
    raw_ptw, avg = _core.discrete.dual_total_correlation(states, probs)
    return {decode_state(s, dec): v for s, v in raw_ptw}, avg


def o_information(joint_distribution: DiscreteDist) -> tuple[dict, float]:
    states, probs, dec = encode_dist(joint_distribution)
    raw_ptw, avg = _core.discrete.o_information(states, probs)
    return {decode_state(s, dec): v for s, v in raw_ptw}, avg


def co_information(joint_distribution: DiscreteDist) -> tuple[dict, float]:
    states, probs, dec = encode_dist(joint_distribution)
    raw_ptw, avg = _core.discrete.co_information(states, probs)
    return {decode_state(s, dec): v for s, v in raw_ptw}, avg


def tse_complexity(
    joint_distribution: DiscreteDist, num_samples: int, seed: int = 0
) -> float:
    states, probs, _ = encode_dist(joint_distribution)
    return _core.discrete.tse_complexity(states, probs, num_samples, seed)


def description_complexity(joint_distribution: DiscreteDist) -> tuple[dict, float]:
    states, probs, dec = encode_dist(joint_distribution)
    raw_ptw, avg = _core.discrete.description_complexity(states, probs)
    return {decode_state(s, dec): v for s, v in raw_ptw}, avg


def connected_information(
    joint_distribution: DiscreteDist, maximum_order: int = -1
) -> list[float]:
    states, probs, _ = encode_dist(joint_distribution)
    max_ord = None if maximum_order == -1 else maximum_order
    return _core.discrete.connected_information(states, probs, max_ord)
