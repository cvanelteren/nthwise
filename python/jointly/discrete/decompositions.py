from __future__ import annotations

from typing import Any, Callable, Iterable
import numpy as np
from .. import _core
from ._codec import encode_dist, encode_dist_pair, decode_state
from .shannon import mutual_information

Atom = tuple[tuple[int, ...], ...]
DiscreteDist = dict[tuple[Any, ...], float]
Sources = dict[tuple[Any, ...], dict[tuple[int, ...], float]]


def local_precompute_sources(joint_distribution: DiscreteDist) -> Sources:
    states, probs, dec = encode_dist(joint_distribution)
    raw = _core.discrete.local_precompute_sources(states, probs)
    if dec is None:
        return raw
    return {decode_state(s, dec): inner for s, inner in raw.items()}


def hmin_discrete_redundancy(
    atom: tuple, state: tuple[Any, ...], sources: dict, joint_distribution: DiscreteDist
) -> float:
    if joint_distribution[state] == 0:
        return 0
    return min(sources[state][a] for a in atom)


def hsx_discrete_redundancy(
    atom: Atom, state: tuple[Any, ...], joint_distribution: DiscreteDist
) -> float:
    if joint_distribution[state] == 0:
        return 0.0
    states, probs, dec = encode_dist(joint_distribution)
    if dec is None:
        enc_state = [int(x) for x in state]
    else:
        enc_state = [dec[col].index(el) for col, el in enumerate(state)]
    return _core.discrete.hsx_discrete_redundancy(
        [list(s) for s in atom], enc_state, states, probs
    )


def mmi_discrete_redundancy(
    atom: Atom,
    inputs: tuple[int, ...],
    target: tuple[int, ...],
    joint_distribution: DiscreteDist,
    single_target_flag: bool = True,
) -> float:
    mn = float("inf")
    if single_target_flag is True:
        atom_inputs = tuple(tuple(inputs[x] for x in a) for a in atom)
        for idxs_x in atom_inputs:
            _, mi = mutual_information(
                idxs_x=idxs_x, idxs_y=target, joint_distribution=joint_distribution
            )
            if mi < mn:
                mn = mi
    else:
        atom_inputs = tuple(tuple(inputs[x] for x in a) for a in atom[0])
        atom_target = tuple(tuple(target[x] for x in a) for a in atom[1])
        for idxs_x in atom_inputs:
            for idxs_y in atom_target:
                _, mi = mutual_information(
                    idxs_x=idxs_x, idxs_y=idxs_y, joint_distribution=joint_distribution
                )
                if mi < mn:
                    mn = mi
    return mn


def ipm_discrete_redundancy(
    atom: Atom,
    inputs: tuple[int, ...],
    target: tuple[int, ...],
    state: tuple[Any, ...],
    sources: Sources,
    joint_distribution: DiscreteDist,
    single_target_flag: bool = True,
) -> float:
    if single_target_flag is True:
        atom_inputs = tuple(tuple(inputs[x] for x in a) for a in atom)
        mn_inputs = hmin_discrete_redundancy(
            atom=atom_inputs,
            state=state,
            sources=sources,
            joint_distribution=joint_distribution,
        )
        h_target = sources[state][target]
        mn_joint = hmin_discrete_redundancy(
            atom=tuple(tuple(sorted(set(a + target))) for a in atom_inputs),
            state=state,
            sources=sources,
            joint_distribution=joint_distribution,
        )
        return mn_inputs + h_target - mn_joint
    else:
        atom_inputs = tuple(tuple(inputs[x] for x in a) for a in atom[0])
        atom_target = tuple(tuple(target[x] for x in a) for a in atom[1])
        mn_inputs = hmin_discrete_redundancy(
            atom=atom_inputs,
            state=state,
            sources=sources,
            joint_distribution=joint_distribution,
        )
        mn_target = hmin_discrete_redundancy(
            atom=atom_target,
            state=state,
            sources=sources,
            joint_distribution=joint_distribution,
        )
        mn_joint = min(
            sources[state][tuple(sorted(set(s1 + s2)))]
            for s1 in atom_inputs
            for s2 in atom_target
        )
        return mn_inputs + mn_target - mn_joint


def isx_discrete_redundancy(
    atom: Atom,
    inputs: tuple[int, ...],
    target: tuple[int, ...],
    state: tuple[Any, ...],
    sources: Sources,
    joint_distribution: DiscreteDist,
    single_target_flag: bool = True,
) -> float:
    if single_target_flag is True:
        atom_inputs = tuple(tuple(inputs[x] for x in a) for a in atom)
        sx_inputs = hsx_discrete_redundancy(
            atom=atom_inputs, state=state, joint_distribution=joint_distribution
        )
        h_target = sources[state][target]
        sx_joint = hsx_discrete_redundancy(
            atom=tuple(tuple(sorted(set(a + target))) for a in atom_inputs),
            state=state,
            joint_distribution=joint_distribution,
        )
        return sx_inputs + h_target - sx_joint
    else:
        atom_inputs = tuple(tuple(inputs[x] for x in a) for a in atom[0])
        atom_target = tuple(tuple(target[x] for x in a) for a in atom[1])
        sx_inputs = hsx_discrete_redundancy(
            atom=atom_inputs, state=state, joint_distribution=joint_distribution
        )
        sx_target = hsx_discrete_redundancy(
            atom=atom_target, state=state, joint_distribution=joint_distribution
        )
        atom_joint = tuple(
            tuple(sorted(set(s1 + s2))) for s1 in atom_inputs for s2 in atom_target
        )
        sx_joint = hsx_discrete_redundancy(
            atom=atom_joint, state=state, joint_distribution=joint_distribution
        )
        return sx_inputs + sx_target - sx_joint


def partial_entropy_decomposition(
    joint_distribution: DiscreteDist,
    redundancy_function: str,
) -> tuple[dict, dict[Atom, float]]:
    n = len(next(iter(joint_distribution)))
    assert n in (2, 3, 4), (
        "Currently, jointly only supports PEDs on 2, 3, and 4-dimensional distributions."
    )
    assert redundancy_function in {"hsx", "hmin"}, (
        "The available redundancy functions are Varley's h_sx and Finn and Lizier's h_min."
    )
    states, probs, dec = encode_dist(joint_distribution)
    ptw, avg = _core.discrete.partial_entropy_decomposition(
        states, probs, redundancy_function
    )
    if dec is not None:
        ptw = {decode_state(s, dec): inner for s, inner in ptw.items()}
    return ptw, avg


def partial_information_decomposition(
    inputs: tuple[int, ...],
    target: tuple[int, ...],
    joint_distribution: DiscreteDist,
    redundancy_function: str,
) -> tuple[dict | None, dict[Atom, float]]:
    assert redundancy_function in {"mmi", "imin", "ipm", "isx"}
    assert len(inputs) in (2, 3, 4)
    states, probs, dec = encode_dist(joint_distribution)
    ix, it = list(inputs), list(target)
    ptw, avg = _core.discrete.partial_information_decomposition(
        ix, it, states, probs, redundancy_function
    )
    if ptw is not None and dec is not None:
        ptw = {
            (decode_state(si, dec, ix), decode_state(st, dec, it)): inner
            for (si, st), inner in ptw.items()
        }
    return ptw, avg


def integrated_information_decomposition(
    inputs: tuple[int, ...],
    target: tuple[int, ...],
    joint_distribution: DiscreteDist,
    redundancy_function: str,
) -> tuple[dict | None, dict]:
    assert redundancy_function in {"mmi", "ipm", "isx"}
    assert len(inputs) in (2, 3, 4)
    assert len(target) in (2, 3)
    states, probs, dec = encode_dist(joint_distribution)
    ix, it = list(inputs), list(target)
    ptw, avg = _core.discrete.integrated_information_decomposition(
        ix, it, states, probs, redundancy_function
    )
    if ptw is not None and dec is not None:
        ptw = {
            (decode_state(si, dec, ix), decode_state(st, dec, it)): inner
            for (si, st), inner in ptw.items()
        }
    return ptw, avg


def generalized_information_decomposition(
    posterior_distribution: DiscreteDist,
    prior_distribution: DiscreteDist,
    redundancy_function: str,
) -> tuple[dict, dict]:
    assert set(prior_distribution.keys()).issuperset(
        set(posterior_distribution.keys())
    ), (
        "The support set of the prior must be a superset of the support set of the posterior."
    )
    assert redundancy_function.lower() in {"hmin", "hsx"}
    sp, pp, sq, pq, dec = encode_dist_pair(posterior_distribution, prior_distribution)
    ptw, avg = _core.discrete.generalized_information_decomposition(
        sp, pp, sq, pq, redundancy_function
    )
    if dec is not None:
        ptw = {decode_state(s, dec): inner for s, inner in ptw.items()}
    return ptw, avg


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
    joint_distribution: DiscreteDist,
) -> dict[str, float]:
    """Exact I_dep partial information decomposition for discrete distributions
    (James, Emenheiser & Crutchfield 2018; Kay & Ince 2018).
    """
    assert len(inputs) == 2, "I_dep currently only supports 2 predictors"
    states, probs, _ = encode_dist(joint_distribution)
    return _core.discrete.idep_partial_information_decomposition(
        list(inputs[0]), list(inputs[1]), list(target), states, probs
    )
