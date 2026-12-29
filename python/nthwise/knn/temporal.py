"""Temporal information estimators in nats (and configurable units for transfer entropy) for continuous time series with KNN methods.

Includes sample entropies, KSG information rates, information decay, information impact,
and within-path continuous transfer entropy.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from operator import index

import numpy as np

from .. import _core
from .._typing import NDArray
from ..utils.utils import _f64_2d, _integer_labels, _integer_lags, _real_array
from .shannon import conditional_mutual_information

_NATS_TO_BITS = 1.0 / float(np.log(2.0))


@dataclass(frozen=True)
class TransferEntropyResult:
    """Result container for within-path KSG continuous transfer entropy.

    Attributes
    ----------
    value : float
        Raw unclipped transfer entropy estimate in ``units``, or ``nan`` when
        support is insufficient or degenerate.
    value_clipped : float
        Non-negative clipped estimate ``max(0.0, value)`` when finite, else ``nan``.
    pointwise : NDArray[np.float64]
        Pointwise transfer entropy values in ``units`` of shape ``(n_effective,)``,
        filled with ``nan`` when estimation fails or support is insufficient.
    units : str
        Information units, ``"bits"`` or ``"nats"``.
    source : tuple[int, ...]
        Source variable indices.
    target : tuple[int, ...]
        Target variable indices.
    condition : tuple[int, ...]
        Additional conditioning variable indices.
    history : int
        Number of past target steps conditioned on.
    lag : int
        Positive prediction lag.
    k : int
        Nearest-neighbor count used for KSG conditional mutual information.
    n_effective : int
        Number of valid within-path embedded transitions.
    n_paths : int
        Number of distinct trajectories contributing at least one transition.
    tie_count : int
        Count of duplicate joint embedded observations before jitter.
    anchor_path_ids : NDArray[np.int64]
        Trajectory identifier for each embedded anchor, shape ``(n_effective,)``.
    anchor_time_ids : NDArray[np.int64]
        Anchor timestamp ``t`` for each embedded transition, shape ``(n_effective,)``.
    target_time_ids : NDArray[np.int64]
        Target timestamp ``t + lag`` for each embedded transition, shape ``(n_effective,)``.
    valid : bool
        ``True`` if KSG estimation succeeded with valid support.
    warnings : tuple[str, ...]
        Diagnostic warnings emitted during support validation or estimation.
    jitter : float
        Standard deviation of optional Gaussian jitter applied before KSG.
    seed : int
        Random seed used when ``jitter > 0``.
    """

    value: float
    value_clipped: float
    pointwise: NDArray[np.float64]
    units: str
    source: tuple[int, ...]
    target: tuple[int, ...]
    condition: tuple[int, ...]
    history: int
    lag: int
    k: int
    n_effective: int
    n_paths: int
    tie_count: int
    anchor_path_ids: NDArray[np.int64]
    anchor_time_ids: NDArray[np.int64]
    target_time_ids: NDArray[np.int64]
    valid: bool
    warnings: tuple[str, ...]
    jitter: float
    seed: int


def _normalize_var_indices(
    spec: int | Sequence[int],
    n_vars: int,
    name: str,
    *,
    allow_empty: bool = False,
) -> tuple[int, ...]:
    if isinstance(spec, (bool, np.bool_)):
        raise TypeError(f"{name} indices must be integers, not bool")
    if isinstance(spec, (int, np.integer)):
        raw = [int(spec)]
    else:
        raw = []
        for item in spec:
            if isinstance(item, (bool, np.bool_)):
                raise TypeError(f"{name} indices must be integers, not bool")
            raw.append(index(item))
    if not raw and not allow_empty:
        raise ValueError(f"{name} must specify at least one variable index")
    seen: set[int] = set()
    out: list[int] = []
    for idx in raw:
        if idx < 0 or idx >= n_vars:
            raise ValueError(
                f"{name} index {idx} is out of bounds for {n_vars} variables"
            )
        if idx in seen:
            raise ValueError(f"{name} contains duplicate variable index {idx}")
        seen.add(idx)
        out.append(idx)
    return tuple(out)


def _validate_positive_int(val: int, name: str) -> int:
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be a positive integer, not bool")
    iv = index(val)
    if iv < 1:
        raise ValueError(f"{name} must be >= 1, got {iv}")
    return iv


def _build_te_indices(
    X: NDArray[np.float64],
    history: int,
    lag: int,
    path_id: Sequence[int] | NDArray[np.integer] | None,
    time_id: Sequence[int] | NDArray[np.integer] | None,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
]:
    """Return flattened (n_obs, n_vars) array and within-path anchor/history/target indices."""
    if X.ndim == 3:
        n_paths, n_time, n_vars = X.shape
        if n_paths == 0 or n_time == 0 or n_vars == 0:
            raise ValueError("X must have non-zero shape along all axes")
        if path_id is None:
            pids = np.arange(n_paths, dtype=np.int64)
        else:
            pids = _integer_labels(path_id)
            if pids.ndim != 1 or pids.shape[0] != n_paths:
                raise ValueError(
                    f"path_id for 3D X must be 1D of length {n_paths}, got shape {pids.shape}"
                )
            if np.unique(pids).size != n_paths:
                raise ValueError("path_id for 3D X must contain unique trajectory identifiers")

        if time_id is None:
            tids = np.arange(n_time, dtype=np.int64)
            x_flat = np.ascontiguousarray(X.reshape(n_paths * n_time, n_vars), dtype=np.float64)
            if n_time < history + lag:
                empty_i = np.empty(0, dtype=np.int64)
                empty_h = np.empty((0, history), dtype=np.int64)
                return x_flat, empty_i, empty_i, empty_h, empty_i, empty_i, empty_i
            anchors = np.arange(history - 1, n_time - lag, dtype=np.int64)
            offsets = np.arange(n_paths, dtype=np.int64) * n_time
            src_idx = (offsets[:, None] + anchors[None, :]).reshape(-1)
            dst_idx = src_idx + lag
            hist_offsets = np.arange(history, dtype=np.int64)
            hist_idx = src_idx[:, None] - hist_offsets[None, :]
            anchor_pids = np.repeat(pids, anchors.size)
            anchor_tids = np.tile(tids[anchors], n_paths)
            target_tids = np.tile(tids[anchors + lag], n_paths)
            return x_flat, src_idx, dst_idx, hist_idx, anchor_pids, anchor_tids, target_tids

        t_arr = _integer_labels(time_id)
        if t_arr.ndim == 1:
            if t_arr.shape[0] != n_time:
                raise ValueError(
                    f"1D time_id for 3D X must have length {n_time}, got {t_arr.shape[0]}"
                )
            t_flat = np.tile(t_arr, n_paths)
        elif t_arr.ndim == 2:
            if t_arr.shape != (n_paths, n_time):
                raise ValueError(
                    f"2D time_id must match (n_paths, n_time)={(n_paths, n_time)}, got {t_arr.shape}"
                )
            t_flat = t_arr.reshape(-1)
        else:
            raise ValueError("time_id for 3D X must be 1D or 2D")
        p_flat = np.repeat(pids, n_time)
        x_flat = np.ascontiguousarray(X.reshape(n_paths * n_time, n_vars), dtype=np.float64)
        return _build_te_indices_ragged(x_flat, history, lag, p_flat, t_flat)

    if X.ndim == 2:
        n_obs, n_vars = X.shape
        if n_obs == 0 or n_vars == 0:
            raise ValueError("X must have non-zero shape along both axes")
        x_flat = np.ascontiguousarray(X, dtype=np.float64)
        if path_id is None:
            p_flat = np.zeros(n_obs, dtype=np.int64)
        else:
            p_flat = _integer_labels(path_id)
            if p_flat.ndim != 1 or p_flat.shape[0] != n_obs:
                raise ValueError(
                    f"path_id for 2D X of shape {X.shape} must be 1D of length {n_obs}, "
                    f"got shape {p_flat.shape}"
                )
        t_flat = None
        if time_id is not None:
            t_flat = _integer_labels(time_id)
            if t_flat.ndim != 1 or t_flat.shape[0] != n_obs:
                raise ValueError(
                    f"time_id for 2D X must be 1D of length {n_obs}, got shape {t_flat.shape}"
                )
        return _build_te_indices_ragged(x_flat, history, lag, p_flat, t_flat)

    raise ValueError(
        f"X must be 2D (n_obs, n_vars) or 3D (n_paths, n_time, n_vars), got shape {X.shape}"
    )


def _build_te_indices_ragged(
    x_flat: NDArray[np.float64],
    history: int,
    lag: int,
    p_flat: NDArray[np.int64],
    t_flat: NDArray[np.int64] | None,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
]:
    n_obs = x_flat.shape[0]
    src_list: list[int] = []
    dst_list: list[int] = []
    hist_list: list[list[int]] = []
    pid_list: list[int] = []
    atid_list: list[int] = []
    ttid_list: list[int] = []

    if t_flat is None:
        # Require contiguous runs per path_id so unrelated segments are never bridged.
        seen_paths: set[int] = set()
        run_start = 0
        while run_start < n_obs:
            pid = int(p_flat[run_start])
            if pid in seen_paths:
                raise ValueError(
                    f"Non-contiguous path_id {pid} encountered without explicit time_id; "
                    "pass time_id to order interleaved trajectories."
                )
            seen_paths.add(pid)
            run_end = run_start + 1
            while run_end < n_obs and int(p_flat[run_end]) == pid:
                run_end += 1
            run_len = run_end - run_start
            for local_t in range(history - 1, run_len - lag):
                row_t = run_start + local_t
                src_list.append(row_t)
                dst_list.append(row_t + lag)
                hist_list.append([row_t - h for h in range(history)])
                pid_list.append(pid)
                atid_list.append(local_t)
                ttid_list.append(local_t + lag)
            run_start = run_end
    else:
        # Group by path_id in order of first appearance, matching exact timestamps.
        path_rows: dict[int, list[int]] = {}
        for row_idx in range(n_obs):
            pid = int(p_flat[row_idx])
            path_rows.setdefault(pid, []).append(row_idx)
        for pid, rows in path_rows.items():
            time_to_row: dict[int, int] = {}
            for row_idx in rows:
                t_val = int(t_flat[row_idx])
                if t_val in time_to_row:
                    raise ValueError(
                        f"Duplicate time_id {t_val} within path_id {pid}"
                    )
                time_to_row[t_val] = row_idx
            for t_val in sorted(time_to_row):
                t_dst = t_val + lag
                if t_dst not in time_to_row:
                    continue
                hist_rows: list[int] = []
                complete = True
                for h in range(history):
                    t_hist = t_val - h
                    if t_hist not in time_to_row:
                        complete = False
                        break
                    hist_rows.append(time_to_row[t_hist])
                if not complete:
                    continue
                src_list.append(time_to_row[t_val])
                dst_list.append(time_to_row[t_dst])
                hist_list.append(hist_rows)
                pid_list.append(pid)
                atid_list.append(t_val)
                ttid_list.append(t_dst)

    if not src_list:
        empty_i = np.empty(0, dtype=np.int64)
        empty_h = np.empty((0, history), dtype=np.int64)
        return x_flat, empty_i, empty_i, empty_h, empty_i, empty_i, empty_i

    return (
        x_flat,
        np.asarray(src_list, dtype=np.int64),
        np.asarray(dst_list, dtype=np.int64),
        np.asarray(hist_list, dtype=np.int64),
        np.asarray(pid_list, dtype=np.int64),
        np.asarray(atid_list, dtype=np.int64),
        np.asarray(ttid_list, dtype=np.int64),
    )


def _count_joint_ties(matrix: NDArray[np.float64]) -> int:
    """Count duplicate observations (columns) in a (d, n_samples) array."""
    n_samples = matrix.shape[1]
    if n_samples <= 1:
        return 0
    rows = np.ascontiguousarray(matrix.T)
    _, counts = np.unique(rows, axis=0, return_counts=True)
    return int(np.sum(counts - 1))


def transfer_entropy(
    X: NDArray[np.floating],
    *,
    source: int | Sequence[int],
    target: int | Sequence[int],
    history: int = 1,
    lag: int = 1,
    condition: int | Sequence[int] = (),
    path_id: Sequence[int] | NDArray[np.integer] | None = None,
    time_id: Sequence[int] | NDArray[np.integer] | None = None,
    k: int = 5,
    units: str = "bits",
    jitter: float = 0.0,
    seed: int = 0,
    p: float = np.inf,
) -> TransferEntropyResult:
    """Estimate within-path continuous transfer entropy with KSG conditional mutual information.

    Constructs strictly within-path positive-lag embeddings
    ``(X_source(t), X_target(t + lag) | X_target_history(t), X_condition(t))``
    where ``X_target_history(t) = (X_target(t), X_target(t - 1), ..., X_target(t - history + 1))``
    and evaluates ``I(X_source(t) : X_target(t + lag) | X_target_history(t), X_condition(t))``
    using :func:`nthwise.knn.conditional_mutual_information`.

    Continuous estimates are returned unclipped in ``units`` and are never divided
    by differential entropy. For binary or discrete targets, route through
    ``nthwise.mixed`` or ``nthwise.discrete`` instead.

    Parameters
    ----------
    X : NDArray[np.floating]
        Trajectory data of shape ``(n_paths, n_time, n_vars)`` or ragged 2D data
        of shape ``(n_obs, n_vars)`` paired with ``path_id``.
    source : int or Sequence[int]
        Variable index or indices for the candidate source ``X_source``.
    target : int or Sequence[int]
        Variable index or indices for the target ``X_target``, disjoint from ``source``.
    history : int, default=1
        Number of past target steps included in ``X_target_history(t)`` (``>= 1``).
    lag : int, default=1
        Positive prediction horizon ``lag >= 1``.
    condition : int or Sequence[int], default=()
        Optional additional conditioning variable index or indices at time ``t``,
        disjoint from ``source`` and ``target``.
    path_id : Sequence[int] or NDArray[np.integer] or None, default=None
        Trajectory identifiers. For 2D ``X``, length ``n_obs`` (defaults to a single
        trajectory when ``None``). For 3D ``X``, optional unique identifiers of length
        ``n_paths``.
    time_id : Sequence[int] or NDArray[np.integer] or None, default=None
        Optional integer timestamps enabling exact within-path alignment across gaps
        or interleaved ``path_id`` entries.
    k : int, default=5
        Number of nearest neighbors for KSG conditional mutual information.
    units : str, default="bits"
        Output units, either ``"bits"`` or ``"nats"``.
    jitter : float, default=0.0
        Non-negative standard deviation of optional Gaussian jitter applied after
        constant-column and tie checks.
    seed : int, default=0
        Random seed for optional jitter.
    p : float, default=np.inf
        Minkowski norm within each variable group passed to KSG CMI.

    Returns
    -------
    result : TransferEntropyResult
        Typed result containing raw unclipped transfer entropy, clipped value,
        pointwise values, effective sample count, tie count, anchor map, and
        support diagnostics.
    """
    arr = np.asarray(_real_array(X, "X"), dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("X must contain only finite real values")

    hist = _validate_positive_int(history, "history")
    lag_i = _validate_positive_int(lag, "lag")
    k_i = _validate_positive_int(k, "k")
    if units not in ("bits", "nats"):
        raise ValueError(f"units must be 'bits' or 'nats', got {units!r}")
    jit = float(jitter)
    if not np.isfinite(jit) or jit < 0.0:
        raise ValueError(f"jitter must be finite and >= 0, got {jitter!r}")

    n_vars = arr.shape[-1]
    src_tuple = _normalize_var_indices(source, n_vars, "source")
    tgt_tuple = _normalize_var_indices(target, n_vars, "target")
    cond_tuple = _normalize_var_indices(
        condition, n_vars, "condition", allow_empty=True
    )

    if set(src_tuple) & set(tgt_tuple):
        raise ValueError("source and target must be disjoint for transfer_entropy")
    if set(src_tuple) & set(cond_tuple):
        raise ValueError("source and condition must be disjoint for transfer_entropy")
    if set(tgt_tuple) & set(cond_tuple):
        raise ValueError(
            "target is already included in the conditioning history; omit target from condition"
        )

    (
        x_flat,
        src_idx,
        dst_idx,
        hist_idx,
        anchor_pids,
        anchor_tids,
        target_tids,
    ) = _build_te_indices(arr, hist, lag_i, path_id, time_id)

    n_eff = int(src_idx.size)
    n_paths_used = int(np.unique(anchor_pids).size) if n_eff > 0 else 0
    warn_list: list[str] = []

    if n_eff == 0:
        warn_list.append(
            f"insufficient_samples: n_effective=0 must exceed k={k_i}"
        )
        return TransferEntropyResult(
            value=float("nan"),
            value_clipped=float("nan"),
            pointwise=np.empty(0, dtype=np.float64),
            units=units,
            source=src_tuple,
            target=tgt_tuple,
            condition=cond_tuple,
            history=hist,
            lag=lag_i,
            k=k_i,
            n_effective=0,
            n_paths=0,
            tie_count=0,
            anchor_path_ids=anchor_pids,
            anchor_time_ids=anchor_tids,
            target_time_ids=target_tids,
            valid=False,
            warnings=tuple(warn_list),
            jitter=jit,
            seed=int(seed),
        )

    # Assemble (d, n_effective) matrices BEFORE early returns so tie counts
    # and constant-column checks are always reported accurately.
    src_mat = x_flat[src_idx][:, list(src_tuple)].T  # (d_src, n_eff)
    tgt_fut_mat = x_flat[dst_idx][:, list(tgt_tuple)].T  # (d_tgt, n_eff)

    hist_blocks = [
        x_flat[hist_idx[:, h]][:, list(tgt_tuple)].T for h in range(hist)
    ]
    z_blocks = list(hist_blocks)
    if cond_tuple:
        z_blocks.append(x_flat[src_idx][:, list(cond_tuple)].T)
    z_mat = np.vstack(z_blocks)  # (d_z, n_eff)

    joint_raw = np.vstack([src_mat, tgt_fut_mat, z_mat])
    ties = _count_joint_ties(joint_raw)
    nan_ptw = np.full(n_eff, np.nan, dtype=np.float64)

    if n_eff <= k_i:
        warn_list.append(
            f"insufficient_samples: n_effective={n_eff} must exceed k={k_i}"
        )
        return TransferEntropyResult(
            value=float("nan"),
            value_clipped=float("nan"),
            pointwise=nan_ptw,
            units=units,
            source=src_tuple,
            target=tgt_tuple,
            condition=cond_tuple,
            history=hist,
            lag=lag_i,
            k=k_i,
            n_effective=n_eff,
            n_paths=n_paths_used,
            tie_count=ties,
            anchor_path_ids=anchor_pids,
            anchor_time_ids=anchor_tids,
            target_time_ids=target_tids,
            valid=False,
            warnings=tuple(warn_list),
            jitter=jit,
            seed=int(seed),
        )

    src_const = np.all(src_mat == src_mat[:, :1], axis=1) | (np.ptp(src_mat, axis=1) == 0.0)
    tgt_const = np.all(tgt_fut_mat == tgt_fut_mat[:, :1], axis=1) | (
        np.ptp(tgt_fut_mat, axis=1) == 0.0
    )
    if bool(np.all(src_const)):
        warn_list.append("constant_source: all source variables have zero variance")
    if bool(np.all(tgt_const)):
        warn_list.append("constant_target: all future target variables have zero variance")

    if warn_list:
        return TransferEntropyResult(
            value=float("nan"),
            value_clipped=float("nan"),
            pointwise=nan_ptw,
            units=units,
            source=src_tuple,
            target=tgt_tuple,
            condition=cond_tuple,
            history=hist,
            lag=lag_i,
            k=k_i,
            n_effective=n_eff,
            n_paths=n_paths_used,
            tie_count=ties,
            anchor_path_ids=anchor_pids,
            anchor_time_ids=anchor_tids,
            target_time_ids=target_tids,
            valid=False,
            warnings=tuple(warn_list),
            jitter=jit,
            seed=int(seed),
        )

    # Drop any individual constant columns in conditioning set (zero information added).
    z_const = np.all(z_mat == z_mat[:, :1], axis=1) | (np.ptp(z_mat, axis=1) == 0.0)
    z_keep = ~z_const
    if not bool(np.all(z_keep)):
        n_dropped = int(np.sum(~z_keep))
        warn_list.append(
            f"constant_conditioning_columns: dropped {n_dropped} zero-variance conditioning coordinate(s)"
        )
        z_mat_use = z_mat[z_keep]
    else:
        z_mat_use = z_mat

    # Drop individual constant coordinates from multivariate source/target if any remain non-constant.
    src_keep = ~src_const
    if not bool(np.all(src_keep)):
        warn_list.append("partial_constant_source: dropped zero-variance source coordinate(s)")
        src_mat_use = src_mat[src_keep]
    else:
        src_mat_use = src_mat

    tgt_keep = ~tgt_const
    if not bool(np.all(tgt_keep)):
        warn_list.append("partial_constant_target: dropped zero-variance target coordinate(s)")
        tgt_fut_use = tgt_fut_mat[tgt_keep]
    else:
        tgt_fut_use = tgt_fut_mat

    d_x = src_mat_use.shape[0]
    d_y = tgt_fut_use.shape[0]
    d_z = z_mat_use.shape[0]

    emb = (
        np.vstack([src_mat_use, tgt_fut_use, z_mat_use])
        if d_z > 0
        else np.vstack([src_mat_use, tgt_fut_use])
    )
    emb = np.ascontiguousarray(emb, dtype=np.float64)

    if jit > 0.0:
        rng = np.random.default_rng(seed)
        emb = emb + rng.normal(0.0, jit, size=emb.shape)

    idxs_x = tuple(range(d_x))
    idxs_y = tuple(range(d_x, d_x + d_y))
    idxs_z = tuple(range(d_x + d_y, d_x + d_y + d_z))

    try:
        ptw_nats, avg_nats = conditional_mutual_information(
            idxs_x, idxs_y, idxs_z, k_i, emb, p=float(p)
        )
    except ValueError as exc:
        warn_list.append(f"ksg_estimation_failed: {exc}")
        return TransferEntropyResult(
            value=float("nan"),
            value_clipped=float("nan"),
            pointwise=nan_ptw,
            units=units,
            source=src_tuple,
            target=tgt_tuple,
            condition=cond_tuple,
            history=hist,
            lag=lag_i,
            k=k_i,
            n_effective=n_eff,
            n_paths=n_paths_used,
            tie_count=ties,
            anchor_path_ids=anchor_pids,
            anchor_time_ids=anchor_tids,
            target_time_ids=target_tids,
            valid=False,
            warnings=tuple(warn_list),
            jitter=jit,
            seed=int(seed),
        )

    scale = _NATS_TO_BITS if units == "bits" else 1.0
    val = float(avg_nats) * scale
    ptw = np.ravel(ptw_nats).astype(np.float64) * scale
    clipped = max(0.0, val) if np.isfinite(val) else float("nan")
    if ties > 0 and jit == 0.0:
        warn_list.append(f"joint_ties_present: {ties} duplicate joint observations")

    return TransferEntropyResult(
        value=val,
        value_clipped=clipped,
        pointwise=ptw,
        units=units,
        source=src_tuple,
        target=tgt_tuple,
        condition=cond_tuple,
        history=hist,
        lag=lag_i,
        k=k_i,
        n_effective=n_eff,
        n_paths=n_paths_used,
        tie_count=ties,
        anchor_path_ids=anchor_pids,
        anchor_time_ids=anchor_tids,
        target_time_ids=target_tids,
        valid=bool(np.isfinite(val)),
        warnings=tuple(warn_list),
        jitter=jit,
        seed=int(seed),
    )


def sample_entropy(
    idx: tuple[int, ...],
    data: NDArray[np.floating],
    m: int = 2,
    r: float = 0.2,
    normalize_r: bool = True,
    norm: float = np.inf,
) -> float:
    """Estimate sample entropy in nats for one row of time-series data of shape (d, n_samples).

    Both counts use the same ``n_samples - m`` starting positions and
    exclude self matches. Distances equal to the tolerance count. When
    normalizing, the population SD is rounded before multiplying by ``r``.

    Parameters
    ----------
    idx : tuple[int, ...]
        Single-element tuple containing the row index of the time series (reads ``idx[0]``).
    data : NDArray[np.floating]
        Continuous time-series data of shape ``(d, n_samples)``.
    m : int, default=2
        Template length for delay vectors.
    r : float, default=0.2
        Template matching tolerance radius. Multiplies the series standard deviation
        when ``normalize_r`` is ``True``.
    normalize_r : bool, default=True
        Scale ``r`` by the population standard deviation of the series when ``True``.
        Use ``r`` as a raw distance threshold when ``False``.
    norm : float, default=np.inf
        Minkowski p-norm for template distances. Defaults to Chebyshev distance.

    Returns
    -------
    entropy : float
        Sample entropy in nats, or ``inf`` if no length-``m + 1`` matches exist or ``n_samples <= m``.
    """
    if len(idx) != 1:
        raise ValueError("sample_entropy requires exactly one row")
    return _core.knn.sample_entropy(
        idx[0], _f64_2d(data), m, float(r), bool(normalize_r), float(norm)
    )


def cross_sample_entropy(
    idx_x: tuple[int, ...],
    idx_y: tuple[int, ...],
    data: NDArray[np.floating],
    m: int = 2,
    r: float = 0.2,
    norm: float = np.inf,
) -> float:
    """Estimate cross-sample entropy in nats between two rows of data of shape (d, n_samples).

    Standardize each row by its own population SD. A constant row
    maps to zeros. Compare every pair of extendible templates, including
    equal starting positions. Distances equal to ``r`` count. With
    ``r=0``, equality uses the exact binary values of the observations.

    Parameters
    ----------
    idx_x : tuple[int, ...]
        Single-element tuple containing the row index of the first time series (reads ``idx_x[0]``).
    idx_y : tuple[int, ...]
        Single-element tuple containing the row index of the second time series (reads ``idx_y[0]``).
    data : NDArray[np.floating]
        Continuous time-series data of shape ``(d, n_samples)``.
    m : int, default=2
        Template length for delay vectors.
    r : float, default=0.2
        Template matching tolerance radius applied to the z-scored series.
    norm : float, default=np.inf
        Minkowski p-norm for template distances. Defaults to Chebyshev distance.

    Returns
    -------
    entropy : float
        Cross-sample entropy in nats, or ``inf`` if no length-``m + 1`` matches exist
        or ``n_samples <= m``.
    """
    if len(idx_x) != 1 or len(idx_y) != 1:
        raise ValueError("cross_sample_entropy requires one row per series")
    return _core.knn.cross_sample_entropy(
        idx_x[0], idx_y[0], _f64_2d(data), m, float(r), float(norm)
    )


def differential_entropy_rate(
    idxs: tuple[int, ...],
    data: NDArray[np.floating],
    k: int = 5,
    lag: int = 1,
    p: float = np.inf,
) -> tuple[NDArray[np.floating], float]:
    """Estimate differential entropy rate in nats on time-series data of shape (d, n_samples).

    Parameters
    ----------
    idxs : tuple[int, ...]
        Row indices of the variables ``X``.
    data : NDArray[np.floating]
        Continuous time-series data of shape ``(d, n_samples)``.
    k : int, default=5
        Number of nearest neighbors for KSG conditional entropy estimation.
    lag : int, default=1
        Number of past time steps in the conditioning history (``1 <= lag < n_samples - 1``).
    p : float, default=np.inf
        Minkowski p-norm for neighbor distances. Defaults to Chebyshev distance.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise differential entropy rate estimates in nats, of shape ``(1, n_samples - lag)``.
    avg : float
        Mean differential entropy rate ``H(X_t | X_{t-1}, ..., X_{t-lag})`` in nats.
    """
    return _core.knn.differential_entropy_rate(
        list(idxs), _f64_2d(data), k, lag, float(p)
    )


def mutual_information_rate(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    data: NDArray[np.floating],
    k: int = 5,
    lag: int = 1,
    p: float = np.inf,
) -> tuple[NDArray[np.floating], float]:
    """Estimate mutual information rate in nats on time-series data of shape (d, n_samples).

    Parameters
    ----------
    idxs_x : tuple[int, ...]
        Row indices of the first variable group ``X``.
    idxs_y : tuple[int, ...]
        Row indices of the second variable group ``Y``.
    data : NDArray[np.floating]
        Continuous time-series data of shape ``(d, n_samples)``.
    k : int, default=5
        Number of nearest neighbors for entropy rate estimates.
    lag : int, default=1
        Number of past time steps in the conditioning history (``1 <= lag < n_samples - 1``).
    p : float, default=np.inf
        Minkowski p-norm for neighbor distances. Defaults to Chebyshev distance.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise mutual information rate estimates in nats, of shape ``(1, n_samples - lag)``.
    avg : float
        Mean mutual information rate between ``X`` and ``Y`` in nats.
    """
    return _core.knn.mutual_information_rate(
        list(idxs_x), list(idxs_y), _f64_2d(data), k, lag, float(p)
    )


def total_correlation_rate(
    idxs: tuple[int, ...],
    data: NDArray[np.floating],
    k: int = 5,
    lag: int = 1,
    p: float = np.inf,
) -> tuple[NDArray[np.floating], float]:
    """Estimate total correlation rate in nats on time-series data of shape (d, n_samples).

    Parameters
    ----------
    idxs : tuple[int, ...]
        Row indices of the variables to include.
    data : NDArray[np.floating]
        Continuous time-series data of shape ``(d, n_samples)``.
    k : int, default=5
        Number of nearest neighbors for entropy rate estimates.
    lag : int, default=1
        Number of past time steps in the conditioning history (``1 <= lag < n_samples - 1``).
    p : float, default=np.inf
        Minkowski p-norm for neighbor distances. Defaults to Chebyshev distance.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise total correlation rate estimates in nats, of shape ``(1, n_samples - lag)``.
    avg : float
        Mean total correlation rate in nats across all embedded time steps.
    """
    return _core.knn.total_correlation_rate(list(idxs), _f64_2d(data), k, lag, float(p))


def dual_total_correlation_rate(
    idxs: tuple[int, ...],
    data: NDArray[np.floating],
    k: int = 5,
    lag: int = 1,
    p: float = np.inf,
) -> tuple[NDArray[np.floating], float]:
    """Estimate dual total correlation rate in nats on time-series data of shape (d, n_samples).

    Parameters
    ----------
    idxs : tuple[int, ...]
        Row indices of the variables to include.
    data : NDArray[np.floating]
        Continuous time-series data of shape ``(d, n_samples)``.
    k : int, default=5
        Number of nearest neighbors for entropy rate estimates.
    lag : int, default=1
        Number of past time steps in the conditioning history (``1 <= lag < n_samples - 1``).
    p : float, default=np.inf
        Minkowski p-norm for neighbor distances. Defaults to Chebyshev distance.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise dual total correlation rate estimates in nats, of shape ``(1, n_samples - lag)``.
    avg : float
        Mean dual total correlation rate in nats across all embedded time steps.
    """
    return _core.knn.dual_total_correlation_rate(
        list(idxs), _f64_2d(data), k, lag, float(p)
    )


def s_information_rate(
    idxs: tuple[int, ...],
    data: NDArray[np.floating],
    k: int = 5,
    lag: int = 1,
    p: float = np.inf,
) -> tuple[NDArray[np.floating], float]:
    """Estimate S-information rate in nats on time-series data of shape (d, n_samples).

    Parameters
    ----------
    idxs : tuple[int, ...]
        Row indices of the variables to include.
    data : NDArray[np.floating]
        Continuous time-series data of shape ``(d, n_samples)``.
    k : int, default=5
        Number of nearest neighbors for entropy rate estimates.
    lag : int, default=1
        Number of past time steps in the conditioning history (``1 <= lag < n_samples - 1``).
    p : float, default=np.inf
        Minkowski p-norm for neighbor distances. Defaults to Chebyshev distance.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise S-information rate estimates in nats, of shape ``(1, n_samples - lag)``.
    avg : float
        Mean S-information rate in nats across all embedded time steps.
    """
    return _core.knn.s_information_rate(list(idxs), _f64_2d(data), k, lag, float(p))


def o_information_rate(
    idxs: tuple[int, ...],
    data: NDArray[np.floating],
    k: int = 5,
    lag: int = 1,
    p: float = np.inf,
) -> tuple[NDArray[np.floating], float]:
    """Estimate O-information rate in nats on time-series data of shape (d, n_samples).

    Parameters
    ----------
    idxs : tuple[int, ...]
        Row indices of the variables to include.
    data : NDArray[np.floating]
        Continuous time-series data of shape ``(d, n_samples)``.
    k : int, default=5
        Number of nearest neighbors for entropy rate estimates.
    lag : int, default=1
        Number of past time steps in the conditioning history (``1 <= lag < n_samples - 1``).
    p : float, default=np.inf
        Minkowski p-norm for neighbor distances. Defaults to Chebyshev distance.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise O-information rate estimates in nats, of shape ``(1, n_samples - lag)``.
    avg : float
        Mean O-information rate in nats across all embedded time steps.
    """
    return _core.knn.o_information_rate(list(idxs), _f64_2d(data), k, lag, float(p))


def information_decay(
    data: NDArray[np.floating],
    lags: list[int] | tuple[int, ...] | NDArray[np.integer] | None = None,
    k: int = 5,
    target_idxs: tuple[int, ...] | None = None,
    source_idxs: tuple[int, ...] | None = None,
    mode: str = "node_to_system",
    algorithm: int = 1,
    p: float = np.inf,
) -> NDArray[np.floating]:
    """Estimate lagged KSG mutual information decay curves in nats on data of shape (d, n_samples).

    Parameters
    ----------
    data : NDArray[np.floating]
        Continuous time-series data of shape ``(d, n_samples)``.
    lags : list[int] | tuple[int, ...] | NDArray[np.integer] | None, default=None
        Non-negative integer lag steps to evaluate. Uses ``range(1, 16)`` when ``None``.
    k : int, default=5
        Number of nearest neighbors for KSG mutual information. Every lag
        must leave at least `k + 1` aligned observations.
    target_idxs : tuple[int, ...] | None, default=None
        Row indices of individual target nodes to evaluate. Uses all rows when ``None``.
    source_idxs : tuple[int, ...] | None, default=None
        Row indices that form the multivariate system state. Uses all rows when ``None``.
    mode : str, default="node_to_system"
        Flow direction: ``"node_to_system"`` (alias ``"source"``) for future system given
        present node, or ``"system_to_node"`` (alias ``"sink"``) for future node given present system.
    algorithm : int, default=1
        KSG mutual information variant: ``1`` for KSG-1 or ``2`` for KSG-2.
    p : float, default=np.inf
        Minkowski p-norm for neighbor distances. Defaults to Chebyshev distance.

    Returns
    -------
    mi_curves : NDArray[np.floating]
        Non-negative lagged mutual information matrix in nats of shape ``(n_targets, n_lags)``.
    """
    lag_list = list(range(1, 16)) if lags is None else _integer_lags(lags)
    return _core.impact.knn_information_decay(
        _f64_2d(data),
        lag_list,
        k,
        list(target_idxs) if target_idxs is not None else None,
        list(source_idxs) if source_idxs is not None else None,
        mode,
        algorithm,
        float(p),
    )


def information_impact(
    data: NDArray[np.floating],
    lags: list[int] | tuple[int, ...] | NDArray[np.integer] | None = None,
    k: int = 5,
    target_idxs: tuple[int, ...] | None = None,
    source_idxs: tuple[int, ...] | None = None,
    mode: str = "node_to_system",
    model: str = "double_exp",
    horizon: str = "infinite",
    algorithm: int = 1,
    p: float = np.inf,
) -> dict:
    """Estimate Information Impact, Asymptotic Information, and node roles in nats on data of shape (d, n_samples).

    Parameters
    ----------
    data : NDArray[np.floating]
        Continuous time-series data of shape ``(d, n_samples)``.
    lags : list[int] | tuple[int, ...] | NDArray[np.integer] | None, default=None
        Non-negative integer lag steps to evaluate. Uses ``range(1, 16)`` when ``None``.
    k : int, default=5
        Number of nearest neighbors for KSG mutual information. Every lag
        must leave at least `k + 1` aligned observations.
    target_idxs : tuple[int, ...] | None, default=None
        Row indices of individual target nodes to evaluate. Uses all rows when ``None``.
    source_idxs : tuple[int, ...] | None, default=None
        Row indices that form the multivariate system state. Uses all rows when ``None``.
    mode : str, default="node_to_system"
        Flow direction: ``"node_to_system"`` (alias ``"source"``) or ``"system_to_node"``
        (alias ``"sink"``).
    model : str, default="double_exp"
        Decay curve model: ``"double_exp"``, ``"single_exp"``, ``"numerical"``, or ``"trapz"``.
    horizon : str, default="infinite"
        Use `"infinite"` or `"finite"` for a continuous integral. For a
        unit-step sum from the first lag select `"discrete_infinite"` or
        `"discrete_finite"`. The finite sum includes the last lag. Numerical
        sums require consecutive lags and a finite horizon.
    algorithm : int, default=1
        KSG mutual information variant: ``1`` for KSG-1 or ``2`` for KSG-2.
    p : float, default=np.inf
        Minkowski p-norm for neighbor distances. Defaults to Chebyshev distance.

    Returns
    -------
    result : dict
        Result dictionary with ``"impact"`` (in nats), ``"asymptotic"`` (in nats),
        ``"roles"``, and ``"mse"`` as 1D arrays of shape ``(n_targets,)``.
        Keys ``"mi_curves"`` and ``"fitted_curves"`` store 2D arrays of shape
        ``(n_targets, n_lags)`` in nats. Key ``"params"`` stores per-node fit
        parameter lists, and ``"lags"`` stores a 1D float array of shape ``(n_lags,)``.
    """
    lag_list = list(range(1, 16)) if lags is None else _integer_lags(lags)
    return _core.impact.knn_information_impact(
        _f64_2d(data),
        lag_list,
        k,
        list(target_idxs) if target_idxs is not None else None,
        list(source_idxs) if source_idxs is not None else None,
        mode,
        model,
        horizon,
        algorithm,
        float(p),
    )


def asymptotic_information(
    data: NDArray[np.floating],
    lags: list[int] | tuple[int, ...] | NDArray[np.integer] | None = None,
    k: int = 5,
    target_idxs: tuple[int, ...] | None = None,
    source_idxs: tuple[int, ...] | None = None,
    mode: str = "node_to_system",
    model: str = "double_exp",
    algorithm: int = 1,
    p: float = np.inf,
) -> NDArray[np.floating]:
    """Estimate Asymptotic Information in nats for each node on time-series data of shape (d, n_samples).

    Parameters
    ----------
    data : NDArray[np.floating]
        Continuous time-series data of shape ``(d, n_samples)``.
    lags : list[int] | tuple[int, ...] | NDArray[np.integer] | None, default=None
        Non-negative integer lag steps to evaluate. Uses ``range(1, 16)`` when ``None``.
    k : int, default=5
        Number of nearest neighbors for KSG mutual information. Every lag
        must leave at least `k + 1` aligned observations.
    target_idxs : tuple[int, ...] | None, default=None
        Row indices of individual target nodes to evaluate. Uses all rows when ``None``.
    source_idxs : tuple[int, ...] | None, default=None
        Row indices that form the multivariate system state. Uses all rows when ``None``.
    mode : str, default="node_to_system"
        Flow direction: ``"node_to_system"`` (alias ``"source"``) or ``"system_to_node"``
        (alias ``"sink"``).
    model : str, default="double_exp"
        Decay curve model: ``"double_exp"``, ``"single_exp"``, ``"numerical"``, or ``"trapz"``.
    algorithm : int, default=1
        KSG mutual information variant: ``1`` for KSG-1 or ``2`` for KSG-2.
    p : float, default=np.inf
        Minkowski p-norm for neighbor distances. Defaults to Chebyshev distance.

    Returns
    -------
    asymptotic : NDArray[np.floating]
        Per-node long-lag mutual information floor ``omega_i`` in nats, of shape ``(n_targets,)``.
    """
    return information_impact(
        data,
        lags=lags,
        k=k,
        target_idxs=target_idxs,
        source_idxs=source_idxs,
        mode=mode,
        model=model,
        algorithm=algorithm,
        p=p,
    )["asymptotic"]
