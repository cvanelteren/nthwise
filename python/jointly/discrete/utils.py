from __future__ import annotations

import itertools
from typing import Any
import numpy as np
from .. import _core
from ._codec import encode_dist, decode_state, encode_2d_array


def make_powerset(iterable: Any) -> itertools.chain:
    xs = list(iterable)
    return itertools.chain.from_iterable(
        itertools.combinations(xs, n) for n in range(len(xs) + 1)
    )


def flatten_nested_tuple(x: tuple[tuple[Any, ...], ...]) -> tuple[Any, ...]:
    return tuple(itertools.chain(*x))


def clean_distribution(joint_distribution: dict[tuple, float]) -> dict:
    return {k: v for k, v in joint_distribution.items() if v > 0.0}


def reduce_state(state: tuple, source: tuple) -> tuple:
    return tuple(state[i] for i in source)


def construct_joint_distribution(data: np.ndarray) -> dict[tuple, float]:
    arr = np.asarray(data)
    assert arr.dtype != "float" and not np.issubdtype(arr.dtype, np.floating), (
        "The array must be discrete-valued variables."
    )
    enc, dec = encode_2d_array(arr)
    states, probs = _core.discrete.construct_joint_distribution(enc)
    return {decode_state(s, dec): p for s, p in zip(states, probs)}


def get_marginal_distribution(
    idxs: tuple, joint_distribution: dict[tuple, float]
) -> dict:
    states, probs, dec = encode_dist(joint_distribution)
    ix = list(idxs)
    out_s, out_p = _core.discrete.get_marginal_distribution(ix, states, probs)
    return {decode_state(s, dec, ix): p for s, p in zip(out_s, out_p)}


def marginalize_out(idxs: tuple, joint_distribution: dict[tuple, float]) -> dict:
    n = len(next(iter(joint_distribution)))
    residuals = tuple(i for i in range(n) if i not in idxs)
    return get_marginal_distribution(residuals, joint_distribution)


def get_all_marginal_distributions(
    joint_distribution: dict[tuple, float],
) -> dict[tuple, dict]:
    n = len(next(iter(joint_distribution)))
    sources = [s for s in make_powerset(range(n)) if s]
    return {s: get_marginal_distribution(s, joint_distribution) for s in sources}


def product_distribution(
    A: dict[tuple, float], B: dict[tuple, float]
) -> dict[tuple, float]:
    result = {}
    for sa, pa in A.items():
        for sb, pb in B.items():
            result[sa + sb] = pa * pb
    return result


def generate_closed_distribution(
    N: int, seed: int | None = None
) -> dict[tuple[int, ...], float]:
    seed_u = 0 if seed is None else int(seed)
    if seed is None:
        seed_u = int(np.random.default_rng().integers(0, 2**63 - 1))
    states, probs = _core.discrete.generate_closed_distribution(N, seed_u)
    return {tuple(s): p for s, p in zip(states, probs)}
