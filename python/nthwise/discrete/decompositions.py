"""Partial entropy, partial information, GID, and Phi-ID decompositions in bits."""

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
    """Precompute local marginal Shannon entropies in bits for all variable subsets.

    Parameters
    ----------
    joint_distribution : dict of tuple to float
        Joint probability distribution mapping state tuples to probabilities.

    Returns
    -------
    dict of tuple to dict of tuple of int to float
        Mapping from each joint state to a dictionary that maps every non-empty
        sorted variable-index tuple to its local entropy `-log2(p)` in bits.
    """
    states, probs, dec = encode_dist(joint_distribution)
    raw = _core.discrete.local_precompute_sources(states, probs)
    if dec is None:
        return raw
    return {decode_state(s, dec): inner for s, inner in raw.items()}


def hmin_discrete_redundancy(
    atom: tuple, state: tuple[Any, ...], sources: dict, joint_distribution: DiscreteDist
) -> float:
    """Compute pointwise minimum-entropy redundancy h_min in bits for an atom.

    Parameters
    ----------
    atom : tuple of tuple of int
        Antichain of source variable-index tuples.
    state : tuple
        Joint state at which to evaluate local redundancy.
    sources : dict of tuple to dict of tuple of int to float
        Precomputed local marginal entropies from `local_precompute_sources`.
    joint_distribution : dict of tuple to float
        Joint probability distribution mapping state tuples to probabilities.

    Returns
    -------
    float
        Local `h_min` redundancy in bits, or `0` when `joint_distribution[state] == 0`.
    """
    if joint_distribution[state] == 0:
        return 0
    return min(sources[state][a] for a in atom)


def hsx_discrete_redundancy(
    atom: Atom, state: tuple[Any, ...], joint_distribution: DiscreteDist
) -> float:
    """Compute pointwise shared-exclusion entropy redundancy h_sx in bits for an atom.

    Parameters
    ----------
    atom : tuple of tuple of int
        Antichain of source variable-index tuples.
    state : tuple
        Joint state at which to evaluate local redundancy.
    joint_distribution : dict of tuple to float
        Joint probability distribution mapping state tuples to probabilities.

    Returns
    -------
    float
        Local `h_sx` redundancy in bits, or `0.0` when `joint_distribution[state] == 0`.
    """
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
    """Compute minimum mutual information (MMI) redundancy in bits for an atom.

    Parameters
    ----------
    atom : tuple
        Antichain of local input indices when `single_target_flag` is `True`,
        or a product atom `(input_atom, target_atom)` when `False`.
    inputs : tuple of int
        Global variable indices for the input sources.
    target : tuple of int
        Global variable indices for the target variables.
    joint_distribution : dict of tuple to float
        Joint probability distribution mapping state tuples to probabilities.
    single_target_flag : bool, default=True
        Selects single-target PID mode when `True` or multi-target Phi-ID mode
        when `False`.

    Returns
    -------
    float
        Minimum mutual information redundancy in bits across sources in `atom`.
    """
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
    """Compute pointwise I_pm mutual information redundancy in bits using h_min.

    Parameters
    ----------
    atom : tuple
        Antichain of local input indices when `single_target_flag` is `True`,
        or a product atom `(input_atom, target_atom)` when `False`.
    inputs : tuple of int
        Global variable indices for the input sources.
    target : tuple of int
        Global variable indices for the target variables.
    state : tuple
        Joint state at which to evaluate local redundancy.
    sources : dict of tuple to dict of tuple of int to float
        Precomputed local marginal entropies from `local_precompute_sources`.
    joint_distribution : dict of tuple to float
        Joint probability distribution mapping state tuples to probabilities.
    single_target_flag : bool, default=True
        Selects single-target PID mode when `True` or multi-target Phi-ID mode
        when `False`.

    Returns
    -------
    float
        Pointwise `I_pm` redundancy in bits.
    """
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
    """Compute pointwise shared-exclusion mutual information redundancy I_sx in bits.

    Parameters
    ----------
    atom : tuple
        Antichain of local input indices when `single_target_flag` is `True`,
        or a product atom `(input_atom, target_atom)` when `False`.
    inputs : tuple of int
        Global variable indices for the input sources.
    target : tuple of int
        Global variable indices for the target variables.
    state : tuple
        Joint state at which to evaluate local redundancy.
    sources : dict of tuple to dict of tuple of int to float
        Precomputed local marginal entropies from `local_precompute_sources`.
    joint_distribution : dict of tuple to float
        Joint probability distribution mapping state tuples to probabilities.
    single_target_flag : bool, default=True
        Selects single-target PID mode when `True` or multi-target Phi-ID mode
        when `False`.

    Returns
    -------
    float
        Pointwise `I_sx` redundancy in bits.
    """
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
    """Compute pointwise and expected Partial Entropy Decomposition (PED) in bits.

    Parameters
    ----------
    joint_distribution : dict of tuple to float
        Joint probability distribution over 2, 3, or 4 discrete variables.
    redundancy_function : {'hsx', 'hmin'}
        Entropy redundancy function to apply on the antichain lattice.

    Returns
    -------
    ptw : dict of tuple to dict of Atom to float
        Mapping from each joint state to a dictionary of local partial entropy
        atoms in bits.
    avg : dict of Atom to float
        Mapping from each antichain atom to its expected partial entropy in bits.
    """
    n = len(next(iter(joint_distribution)))
    assert n in (2, 3, 4), (
        "Currently, nthwise only supports PEDs on 2, 3, and 4-dimensional distributions."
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
    """Compute Partial Information Decomposition (PID) of a discrete distribution in bits.

    Parameters
    ----------
    inputs : tuple of int
        Global variable indices for 2, 3, or 4 input sources.
    target : tuple of int
        Global variable indices for the target variable group.
    joint_distribution : dict of tuple to float
        Joint probability distribution mapping state tuples to probabilities.
    redundancy_function : {'mmi', 'imin', 'ipm', 'isx'}
        Redundancy function used to define partial information atoms.

    Returns
    -------
    ptw : dict of tuple to dict of Atom to float or None
        Mapping from `(input_state, target_state)` pairs to local PID atoms in
        bits for `'ipm'` and `'isx'`, or `None` for `'mmi'` and `'imin'`.
    avg : dict of Atom to float
        Mapping from each antichain atom (indexed `0` to `len(inputs) - 1`) to
        its expected partial information in bits.
    """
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
    """Compute Integrated Information Decomposition (Phi-ID) over a product lattice in bits.

    Parameters
    ----------
    inputs : tuple of int
        Global variable indices for 2, 3, or 4 input sources.
    target : tuple of int
        Global variable indices for 2 or 3 target variables.
    joint_distribution : dict of tuple to float
        Joint probability distribution mapping state tuples to probabilities.
    redundancy_function : {'mmi', 'ipm', 'isx'}
        Redundancy function used over the product antichain lattice.

    Returns
    -------
    ptw : dict of tuple to dict of tuple to float or None
        Mapping from `(input_state, target_state)` pairs to local product-atom
        values in bits for `'ipm'` and `'isx'`, or `None` for `'mmi'`.
    avg : dict of tuple to float
        Mapping from each product atom `(input_atom, target_atom)` to its
        expected partial information in bits.
    """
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
    """Compute pointwise and expected Generalized Information Decomposition (GID) in bits.

    Decomposes the Kullback-Leibler divergence from `prior_distribution` to
    `posterior_distribution` into partial entropy differences on the antichain lattice.

    Parameters
    ----------
    posterior_distribution : dict of tuple to float
        Posterior joint distribution over 2, 3, or 4 discrete variables.
    prior_distribution : dict of tuple to float
        Prior joint distribution whose support must be a superset of the
        posterior support.
    redundancy_function : {'hmin', 'hsx'}
        Case-insensitive entropy redundancy function for the underlying PED.

    Returns
    -------
    ptw : dict of tuple to dict of Atom to float
        Mapping from each posterior state to local partial divergence atoms in bits.
    avg : dict of Atom to float
        Mapping from each antichain atom to its expected partial divergence in bits.
    """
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
    """Compute the representational complexity of a partial information decomposition.

    Weights each atom's partial information by the minimum or maximum source
    cardinality within that atom and normalizes by the total information.

    Parameters
    ----------
    avg : dict of Atom to float
        Expected partial entropy or partial information values keyed by antichain atom.
    comparator : Callable[[Iterable[int]], int], default=min
        Reduction over source-subset sizes within an atom (`min`, `max`,
        `np.min`, or `np.max`).

    Returns
    -------
    float
        Dimensionless representational complexity score.
    """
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
    """Compute the exact bivariate I_dep Partial Information Decomposition in bits.

    Implements the dependency decomposition of James, Emenheiser, and
    Crutchfield (2018) and Kay and Ince (2018) for two predictor groups.

    Parameters
    ----------
    inputs : tuple of (tuple of int, tuple of int)
        Two tuples of global variable indices defining the two predictor groups.
    target : tuple of int
        Global variable indices defining the target group.
    joint_distribution : dict of tuple to float
        Joint probability distribution mapping state tuples to probabilities.

    Returns
    -------
    dict of str to float
        Dictionary with keys `'unq0'`, `'unq1'`, `'red'`, and `'syn'` giving the
        unique, redundant, and synergistic components in bits.
    """
    assert len(inputs) == 2, "I_dep currently only supports 2 predictors"
    states, probs, _ = encode_dist(joint_distribution)
    return _core.discrete.idep_partial_information_decomposition(
        list(inputs[0]), list(inputs[1]), list(target), states, probs
    )
