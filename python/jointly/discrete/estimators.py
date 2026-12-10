from __future__ import annotations

from typing import Any, Callable, Sequence
import numpy as np
from numpy.typing import NDArray
from .. import _core
from ._codec import encode_2d_array, decode_state

DiscreteDist = dict[tuple[Any, ...], float]


def dirichlet_probabilities(
    data: NDArray[Any],
    prior: str | Sequence[float],
    alphabet: Sequence[Any] | None = None,
) -> DiscreteDist:
    arr = np.asarray(data)
    assert len(arr.shape) == 2, "The data must be two-dimensional."
    enc, dec = encode_2d_array(arr)

    alpha_enc = None
    if alphabet is not None:
        if dec is None:
            alpha_enc = [[int(x) for x in s] for s in alphabet]
        else:
            enc_maps = [{v: i for i, v in enumerate(d)} for d in dec]
            alpha_enc = []
            for s in alphabet:
                row = []
                for col, el in enumerate(s):
                    idx = enc_maps[col].get(el)
                    if idx is None:
                        idx = len(dec[col])
                        enc_maps[col][el] = idx
                        dec[col].append(el)
                    row.append(idx)
                alpha_enc.append(row)

    if isinstance(prior, str):
        assert prior in {"mle", "laplace", "jeffreys", "perks"}
        states, probs = _core.discrete.dirichlet_probabilities(
            enc, prior, None, alpha_enc
        )
    else:
        prior_vec = [float(x) for x in prior]
        states, probs = _core.discrete.dirichlet_probabilities(
            enc, None, prior_vec, alpha_enc
        )
    return {decode_state(s, dec): p for s, p in zip(states, probs)}


def plugin_probabilities(data: NDArray[Any]) -> DiscreteDist:
    return dirichlet_probabilities(data, prior="mle")


def miller_madow_entropy(data: NDArray[Any]) -> float:
    enc, _ = encode_2d_array(data)
    return _core.discrete.miller_madow_entropy(enc)


def grassberger_entropy(data: NDArray[Any]) -> float:
    arr = np.asarray(data)
    assert len(arr.shape) == 2, (
        "The data array must be two-dimensional, in channels x time format."
    )
    enc, _ = encode_2d_array(arr)
    return _core.discrete.grassberger_entropy(enc)


def chao_shen_entropy(data: NDArray[Any]) -> float:
    enc, _ = encode_2d_array(data)
    return _core.discrete.chao_shen_entropy(enc)


def dirichlet_entropy(
    data: NDArray[Any],
    alphabet: Sequence[Any] | None = None,
    alpha: float | None = None,
) -> float:
    arr = np.asarray(data)
    assert len(arr.shape) == 2, "Data must be 2D: channels x samples"
    enc, dec = encode_2d_array(arr)
    alpha_enc = None
    if alphabet is not None:
        if dec is None:
            alpha_enc = [[int(x) for x in s] for s in alphabet]
        else:
            enc_maps = [{v: i for i, v in enumerate(d)} for d in dec]
            alpha_enc = []
            for s in alphabet:
                row = []
                for col, el in enumerate(s):
                    idx = enc_maps[col].get(el)
                    if idx is None:
                        idx = len(dec[col])
                        enc_maps[col][el] = idx
                        dec[col].append(el)
                    row.append(idx)
                alpha_enc.append(row)
    return _core.discrete.dirichlet_entropy(enc, alpha_enc, alpha)


def panzeri_treves_mutual_information(
    idxs_x: tuple[int, ...], idxs_y: tuple[int, ...], data: NDArray[Any]
) -> float:
    enc, _ = encode_2d_array(data)
    return _core.discrete.panzeri_treves_mutual_information(
        list(idxs_x), list(idxs_y), enc
    )


def mutual_information(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    data: NDArray[Any],
    estimator: Callable[..., float],
    **entropy_kwargs,
) -> float:
    joint = idxs_x + idxs_y
    return (
        estimator(data[list(idxs_x), :], **entropy_kwargs)
        + estimator(data[list(idxs_y), :], **entropy_kwargs)
        - estimator(data[list(joint), :], **entropy_kwargs)
    )


def conditional_mutual_information(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    idxs_z: tuple[int, ...],
    data: NDArray[Any],
    estimator: Callable[..., float],
    **entropy_kwargs,
) -> float:
    xz = idxs_x + idxs_z
    yz = idxs_y + idxs_z
    xyz = idxs_x + idxs_y + idxs_z
    return (
        estimator(data[list(xz), :], **entropy_kwargs)
        + estimator(data[list(yz), :], **entropy_kwargs)
        - estimator(data[list(idxs_z), :], **entropy_kwargs)
        - estimator(data[list(xyz), :], **entropy_kwargs)
    )


def total_correlation(
    idxs: tuple[int, ...],
    data: NDArray[Any],
    estimator: Callable[..., float],
    **entropy_kwargs,
) -> float:
    h_marginals = sum(estimator(data[i : i + 1, :], **entropy_kwargs) for i in idxs)
    h_joint = estimator(data[list(idxs), :], **entropy_kwargs)
    return h_marginals - h_joint


def delta_k(
    k: int,
    idxs: tuple[int, ...],
    data: NDArray[Any],
    estimator: Callable[..., float],
    **entropy_kwargs,
) -> float:
    N = len(idxs)
    h_marginals = {i: estimator(data[i : i + 1, :], **entropy_kwargs) for i in idxs}
    h_marginals_total = sum(h_marginals.values())
    h_joint_whole = estimator(data[list(idxs), :], **entropy_kwargs)
    tc_whole = h_marginals_total - h_joint_whole
    tc_parts = 0.0
    for i in idxs:
        residuals = tuple(j for j in idxs if j != i)
        h_joint_reduced = estimator(data[list(residuals), :], **entropy_kwargs)
        tc_parts += (h_marginals_total - h_marginals[i]) - h_joint_reduced
    return (N - k) * tc_whole - tc_parts


def s_information(
    idxs: tuple[int, ...],
    data: NDArray[Any],
    estimator: Callable[..., float],
    **entropy_kwargs,
) -> float:
    return delta_k(k=0, idxs=idxs, data=data, estimator=estimator, **entropy_kwargs)


def dual_total_correlation(
    idxs: tuple[int, ...],
    data: NDArray[Any],
    estimator: Callable[..., float],
    **entropy_kwargs,
) -> float:
    return delta_k(k=1, idxs=idxs, data=data, estimator=estimator, **entropy_kwargs)


def o_information(
    idxs: tuple[int, ...],
    data: NDArray[Any],
    estimator: Callable[..., float],
    **entropy_kwargs,
) -> float:
    return -delta_k(k=2, idxs=idxs, data=data, estimator=estimator, **entropy_kwargs)
