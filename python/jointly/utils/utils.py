from __future__ import annotations

import itertools as it
from typing import Iterable
import numpy as np
from numpy.typing import NDArray


def check_idxs(
    idxs: tuple[int, ...] | None, data: NDArray[np.floating]
) -> tuple[int, ...]:
    if idxs is None:
        return tuple(range(data.shape[0]))
    return tuple(idxs)


def make_powerset(iterable: Iterable) -> it.chain:
    xs = list(iterable)
    return it.chain.from_iterable(it.combinations(xs, n) for n in range(len(xs) + 1))
