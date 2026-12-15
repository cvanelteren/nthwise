"""Partial entropy, partial information, GID, and Phi-ID decompositions in bits."""

from __future__ import annotations

from collections.abc import Iterable
from math import fsum
from typing import Any, Callable

from .. import _core
from ..utils.utils import _representational_complexity
from ._codec import _validate_distribution, decode_state, encode_dist, encode_dist_pair
from .shannon import mutual_information  # noqa: F401 - Keep the existing re-export.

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
        Local `h_min` redundancy in bits, or `0` off support.
    """
    _validate_distribution(joint_distribution)
    if not atom or any(not a for a in atom):
        raise ValueError("Expected a nonempty antichain of nonempty sources.")
    if joint_distribution.get(state, 0) == 0:
        return 0
    return min(sources[state][tuple(sorted(set(a)))] for a in atom)


def _encoded_event(state, joint_distribution):
    states, probs, dec = encode_dist(joint_distribution)
    if dec is None:
        enc_state = [int(x) for x in state]
    else:
        enc_state = [dec[col].index(el) for col, el in enumerate(state)]
    return enc_state, states, probs


def _event_groups(atom, inputs, target, single_target_flag):
    def project(groups, ids):
        if not groups:
            raise ValueError("Expected a nonempty antichain of nonempty sources.")
        n = len(ids)
        projected = []
        for g in groups:
            if not g:
                raise ValueError("Expected nonempty sources in each redundancy atom.")
            sel = set()
            for i in g:
                if isinstance(i, bool) or not isinstance(i, int):
                    try:
                        import numpy as _np

                        if isinstance(i, _np.bool_) or not isinstance(i, _np.integer):
                            raise ValueError("Atom indices must be non-negative integers in range.")
                    except ImportError:
                        raise ValueError("Atom indices must be non-negative integers in range.")
                idx = int(i)
                if not 0 <= idx < n:
                    raise ValueError("Atom indices must be non-negative integers in range.")
                sel.add(ids[idx])
            projected.append(tuple(sorted(sel)))
        return tuple(projected)

    if single_target_flag:
        if not target:
            raise ValueError("Expected nonempty target indices.")
        return project(atom, inputs), (tuple(sorted(set(target))),)
    return project(atom[0], inputs), project(atom[1], target)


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
        Local `h_sx` redundancy in bits, or `0.0` off support.
    """
    _validate_distribution(joint_distribution)
    if not atom or any(not s for s in atom):
        raise ValueError("Expected a nonempty antichain of nonempty sources.")
    if joint_distribution.get(state, 0) == 0:
        return 0.0
    enc_state, states, probs = _encoded_event(state, joint_distribution)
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
    left, right = _event_groups(atom, inputs, target, single_target_flag)
    states, probs, _ = encode_dist(joint_distribution)
    return _core.discrete._mmi_redundancy(left, right, states, probs)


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
        Pointwise `I_pm` redundancy in bits, zero by convention off support.
    """
    _validate_distribution(joint_distribution)
    if joint_distribution.get(state, 0) == 0:
        return 0.0
    left, right = _event_groups(atom, inputs, target, single_target_flag)
    h = sources[state]
    x = min(h[a] for a in left)
    y = min(h[b] for b in right)
    z = min(h[tuple(sorted(set(a).union(b)))] for a in left for b in right)
    score = fsum((x, y, -z))
    if abs(score) > 1e-5 * z:
        return score
    # Subtracting separately rounded surprisals can hide the entire signal.
    return _core.discrete._information_redundancy(
        left, right, *_encoded_event(state, joint_distribution), False
    )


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
        Retained for compatibility. The score uses the two event unions
        and their intersection directly to preserve small log ratios.
    joint_distribution : dict of tuple to float
        Joint probability distribution mapping state tuples to probabilities.
    single_target_flag : bool, default=True
        Selects single-target PID mode when `True` or multi-target Phi-ID mode
        when `False`.

    Returns
    -------
    float
        Pointwise `I_sx` redundancy in bits, zero by convention off support.
    """
    _validate_distribution(joint_distribution)
    if joint_distribution.get(state, 0) == 0:
        return 0.0
    left, right = _event_groups(atom, inputs, target, single_target_flag)
    return _core.discrete._information_redundancy(
        left, right, *_encoded_event(state, joint_distribution), True
    )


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

    Decomposes `D_KL(posterior_distribution || prior_distribution)` into partial
    entropy differences on the antichain lattice. For a very small total,
    use `kullback_leibler_divergence` directly. Rounding the signed atoms
    separately can lose precision when they cancel.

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
    return _representational_complexity(avg, comparator)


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
    if len(inputs) != 2:
        raise ValueError("I_dep requires exactly two predictors.")
    states, probs, _ = encode_dist(joint_distribution)
    return _core.discrete.idep_partial_information_decomposition(
        list(inputs[0]), list(inputs[1]), list(target), states, probs
    )
