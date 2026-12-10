from __future__ import annotations

from typing import Any, Callable, Iterable
import numpy as np
from numpy.typing import NDArray
from .. import _core
from .shannon import mutual_information
from .utils import _f64_2d

Atom = tuple[tuple[int, ...], ...]


def unpack_atom(atom: Atom) -> set[int]:
    varset: set[int] = set()
    for s in {*atom}:
        varset.update(set(s))
    return varset


def local_precompute_sources(
    data: NDArray[np.floating], cov: NDArray[np.floating] | None = None
) -> dict[tuple[int, ...], NDArray[np.floating]]:
    c_arg = _f64_2d(cov) if cov is not None else None
    return _core.gaussian.local_precompute_sources(_f64_2d(data), c_arg)


def hmin_differential_redundancy(
    atom: Atom, sources: dict
) -> NDArray[np.floating]:
    N = sources[atom[0]].shape[1]
    h_min = np.repeat(np.inf, N)
    for source in atom:
        h_min = np.minimum(h_min, sources[source])
    return h_min


def mmi_differential_redundancy(
    atom: Atom,
    inputs: tuple[int, ...],
    target: tuple[int, ...],
    cov: NDArray[np.floating],
    single_target_flag: bool = True,
) -> float:
    mn = np.inf
    if single_target_flag is True:
        atom_inputs = tuple(tuple(inputs[x] for x in a) for a in atom)
        for idxs_x in atom_inputs:
            mi = mutual_information(idxs_x=idxs_x, idxs_y=target, cov=cov)
            if mi < mn:
                mn = mi
    else:
        atom_inputs = tuple(tuple(inputs[x] for x in a) for a in atom[0])
        atom_targets = tuple(tuple(target[i] for i in x) for x in atom[1])
        for idxs_x in atom_inputs:
            for idxs_y in atom_targets:
                mi = mutual_information(idxs_x=idxs_x, idxs_y=idxs_y, cov=cov)
                if mi < mn:
                    mn = mi
    return float(mn)


def ipm_differential_redundancy(
    atom: Atom,
    inputs: tuple[int, ...],
    target: tuple[int, ...],
    sources: dict[tuple[int, ...], NDArray[np.floating]],
    single_target_flag: bool = True,
) -> NDArray[np.floating]:
    num_inputs = len(inputs)
    num_target = len(target)
    target_ = tuple(range(num_inputs, num_inputs + num_target))
    if single_target_flag is True:
        mn_inputs = hmin_differential_redundancy(atom=atom, sources=sources)
        mn_target = sources[target_]
        mn_joint = hmin_differential_redundancy(
            tuple(x + target_ for x in atom), sources=sources
        )
    else:
        atom_inputs = atom[0]
        atom_targets = tuple(tuple(target_[i] for i in x) for x in atom[1])
        mn_inputs = hmin_differential_redundancy(atom=atom_inputs, sources=sources)
        mn_target = hmin_differential_redundancy(atom=atom_targets, sources=sources)
        mn_joint = np.repeat(np.inf, repeats=mn_inputs.shape[1])
        for s1 in atom_inputs:
            for s2 in atom_targets:
                mn_joint = np.minimum(mn_joint, sources[s1 + s2])
    return mn_inputs + mn_target - mn_joint


def partial_information_decomposition(
    inputs: tuple[int, ...],
    target: tuple[int, ...],
    data: NDArray[np.floating] | None = None,
    cov: NDArray[np.floating] | None = None,
    redundancy_function: str = "ipm",
) -> Any:
    assert redundancy_function in {"ipm", "mmi"}
    if redundancy_function == "ipm":
        assert data is not None, "You must provide data for the ipm redundancy function."
    assert len(inputs) in (2, 3, 4)
    d_arg = _f64_2d(data) if data is not None else None
    c_arg = _f64_2d(cov) if cov is not None else None
    return _core.gaussian.partial_information_decomposition(
        list(inputs), list(target), d_arg, c_arg, redundancy_function
    )


def integrated_information_decomposition(
    inputs: tuple[int, ...],
    target: tuple[int, ...],
    data: NDArray[np.floating] | None = None,
    cov: NDArray[np.floating] | None = None,
    redundancy_function: str = "ipm",
) -> Any:
    assert redundancy_function in {"ipm", "mmi"}
    if redundancy_function == "ipm":
        assert data is not None, "You must provide data for the ipm redundancy function."
    assert len(inputs) in (2, 3, 4)
    assert len(target) in (2, 3)
    d_arg = _f64_2d(data) if data is not None else None
    c_arg = _f64_2d(cov) if cov is not None else None
    return _core.gaussian.integrated_information_decomposition(
        list(inputs), list(target), d_arg, c_arg, redundancy_function
    )


def partial_entropy_decomposition(
    data: NDArray[np.floating],
    inputs: tuple[int, ...] | None = None,
    cov: NDArray[np.floating] | None = None,
) -> tuple[dict[Atom, NDArray[np.floating]], dict[Atom, float]]:
    c_arg = _f64_2d(cov) if cov is not None else None
    return _core.gaussian.partial_entropy_decomposition(
        _f64_2d(data), list(inputs) if inputs is not None else None, c_arg
    )


def generalized_information_decomposition(
    inputs: tuple[int, ...],
    data: NDArray[np.floating],
    cov_posterior: NDArray[np.floating],
    cov_prior: NDArray[np.floating],
) -> tuple[dict[Atom, NDArray[np.floating]], dict[Atom, float]]:
    return _core.gaussian.generalized_information_decomposition(
        list(inputs), _f64_2d(data), _f64_2d(cov_posterior), _f64_2d(cov_prior)
    )


def representational_complexity(
    avg: dict[Atom, float], comparator: Callable[[Iterable[int]], int] = min
) -> float:
    assert comparator in (min, max, np.min, np.max), "The comparator must be min or max"
    rc = 0.0
    for atom in avg.keys():
        rc += avg[atom] * comparator([len(source) for source in atom])
    return float(rc / sum(avg.values()))


def idep_partial_information_decomposition(
    inputs: tuple[tuple[int, ...], tuple[int, ...]],
    target: tuple[int, ...],
    cov: NDArray[np.floating] | None,
    data: NDArray[np.floating] | None = None,
) -> dict[str, float]:
    assert len(inputs) == 2, "I_dep currently only supports 2 predictors"
    if cov is None:
        assert data is not None, "You must provide something"
    c_arg = _f64_2d(cov) if cov is not None else None
    d_arg = _f64_2d(data) if data is not None else None
    return _core.gaussian.idep_partial_information_decomposition(
        list(inputs[0]), list(inputs[1]), list(target), c_arg, d_arg
    )
