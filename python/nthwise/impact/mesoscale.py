"""Trajectory-aware mesoscale driver and barrier collider-trap diagnostics.

Provides Python-first diagnostics built on existing ``nthwise.knn`` and
``nthwise.mixed`` kernels without adding new compiled kernels:

- :func:`mesoscale_drivers`: strictly within-path lagged mutual information,
  self-memory ablation, conditional MI, finite-horizon quadrature areas, and
  jitter sensitivity.
- :func:`barrier_diagnostic`: paired unconditional versus barrier-conditioned
  scores on a common outcome with slice covariance distortion, sign-flip
  detection, explicit missing-support guards, and trajectory-level block
  bootstrap uncertainty.
- :func:`screen_and_rank`: combines unconditional and barrier rankings,
  bootstrap-standardized rank shifts, calibrated null flags, and perturbation
  priorities without silently dropping low-variance or zero-marginal candidates.
"""

from __future__ import annotations

import hashlib
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from operator import index
from typing import Any

import numpy as np

from .._typing import NDArray
from ..utils.utils import _integer_labels, _integer_lags, _real_array

_NATS_TO_BITS = 1.0 / float(np.log(2.0))
_BITS_TO_NATS = float(np.log(2.0))


def _trapezoid(y: NDArray[np.float64], x: NDArray[np.float64]) -> float:
    """Lazy NumPy 1.x / 2.x trapezoidal integrator (safe on NumPy 2.4+ where trapz is removed)."""
    fn = getattr(np, "trapezoid", None)
    if fn is None:
        fn = np.trapz
    return float(fn(y, x=x))


def _is_constant_1d(x: NDArray[np.float64]) -> bool:
    """Exact constant-array check performed before centering to avoid float roundoff."""
    if x.size <= 1:
        return True
    return bool(np.all(x == x[0])) or float(np.ptp(x)) == 0.0


def _is_constant_columns(X: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Exact per-column constant check performed before centering."""
    if X.shape[0] <= 1:
        return np.ones(X.shape[1], dtype=np.bool_)
    return np.all(X == X[0:1, :], axis=0) | (np.ptp(X, axis=0) == 0.0)


def _validate_bool_mask(
    mask: Any, expected_shape: tuple[int, ...], name: str = "mask"
) -> NDArray[np.bool_]:
    """Validate boolean (or exact 0/1 integer) mask without silently coercing NaNs to True."""
    raw = np.asarray(mask)
    if raw.shape != expected_shape:
        raise ValueError(
            f"{name} must have shape {expected_shape}, got {raw.shape}"
        )
    if raw.dtype == np.bool_:
        return raw.copy()
    if raw.dtype.kind in "iu":
        if not bool(np.all((raw == 0) | (raw == 1))):
            raise ValueError(f"{name} integer entries must be 0 or 1")
        return raw.astype(np.bool_)
    raise ValueError(
        f"{name} must be a boolean array (or exact 0/1 integers) without NaNs, "
        f"got dtype {raw.dtype}"
    )


def _validate_aux_1d(
    value: Any,
    n_groups: int,
    name: str,
    *,
    is_bool: bool = False,
) -> NDArray[Any]:
    """Require strict 1D shape (n_groups,) for auxiliary screening vectors."""
    if is_bool:
        return _validate_bool_mask(value, (n_groups,), name=name)
    arr = np.asarray(_real_array(value, name), dtype=np.float64)
    if arr.ndim != 1 or arr.shape != (n_groups,):
        raise ValueError(
            f"{name} must be a 1D array of shape ({n_groups},), got shape {arr.shape}"
        )
    return arr


@dataclass(frozen=True)
class DiagnosticProvenance:
    """Immutable provenance metadata binding target, horizon, units, and selector.

    Downstream comparisons can call :meth:`check_compatible` so analyses never
    silently mix incompatible readouts, horizons, units, or candidate-varying
    remainders.
    """

    readout: tuple[int, ...] | str
    horizon: int | float | tuple[int, ...] | None
    units: str
    estimator: str
    fate_name: str | None = None
    selector_name: str | None = None
    action_spec: str | None = None
    candidate_varying_target: bool = False

    def check_compatible(
        self,
        other: DiagnosticProvenance,
        *,
        allow_candidate_varying: bool = False,
        allow_different_selector: bool = False,
    ) -> None:
        """Raise ``ValueError`` if two diagnostics do not share a compatible target."""
        if not allow_candidate_varying and (
            self.candidate_varying_target or other.candidate_varying_target
        ):
            raise ValueError(
                "Cannot compare results with candidate_varying_target=True as a fixed set function; "
                "pass allow_candidate_varying=True for exploratory comparisons."
            )
        mismatches: list[str] = []
        if self.readout != other.readout:
            mismatches.append(f"readout ({self.readout!r} vs {other.readout!r})")
        if self.horizon != other.horizon:
            mismatches.append(f"horizon ({self.horizon!r} vs {other.horizon!r})")
        if self.units != other.units:
            mismatches.append(f"units ({self.units!r} vs {other.units!r})")
        if self.estimator != other.estimator:
            mismatches.append(f"estimator ({self.estimator!r} vs {other.estimator!r})")
        if self.fate_name != other.fate_name:
            mismatches.append(f"fate_name ({self.fate_name!r} vs {other.fate_name!r})")
        if not allow_different_selector and self.selector_name != other.selector_name:
            mismatches.append(
                f"selector_name ({self.selector_name!r} vs {other.selector_name!r})"
            )
        if self.action_spec != other.action_spec:
            mismatches.append(
                f"action_spec ({self.action_spec!r} vs {other.action_spec!r})"
            )
        if mismatches:
            raise ValueError(
                "Incompatible diagnostic provenance: " + ", ".join(mismatches)
            )


@dataclass(frozen=True)
class MesoscaleDriversResult:
    """Typed output of :func:`mesoscale_drivers` with bound target provenance."""

    group_names: tuple[str, ...]
    lags: NDArray[np.int64]
    mi_external: NDArray[np.float64]
    mi_external_clipped: NDArray[np.float64]
    mi_self: NDArray[np.float64]
    mi_self_clipped: NDArray[np.float64]
    cmi_conditional: NDArray[np.float64]
    cmi_conditional_clipped: NDArray[np.float64]
    self_to_external_ratio: NDArray[np.float64]
    self_to_external_curve: NDArray[np.float64]
    area_external: NDArray[np.float64]
    area_external_clipped: NDArray[np.float64]
    area_self: NDArray[np.float64]
    area_conditional: NDArray[np.float64]
    sample_counts: NDArray[np.int64]
    tie_counts: NDArray[np.int64]
    valid_mask: NDArray[np.bool_]
    constant_groups: NDArray[np.bool_]
    readout_member_groups: NDArray[np.bool_]
    jitter_sensitivity: NDArray[np.float64]
    jitter_sensitivity_max: NDArray[np.float64]
    selected: tuple[int, ...]
    remainder_mode: str
    candidate_varying_target: bool
    units: str
    path_ids: NDArray[np.int64]
    anchor_path_ids_by_lag: tuple[NDArray[np.int64], ...]
    anchor_time_ids_by_lag: tuple[NDArray[np.int64], ...]
    warnings: tuple[str, ...]
    provenance: DiagnosticProvenance


@dataclass(frozen=True)
class BarrierSliceMetrics:
    """Per-slice association, covariance, support, and warning diagnostics."""

    label: str
    width: float | None
    mask: NDArray[np.bool_]
    count: int
    n_paths: int
    valid: bool
    reason: str | None
    mi_unsigned: NDArray[np.float64]
    mi_unsigned_clipped: NDArray[np.float64]
    mi_signed: NDArray[np.float64]
    pearson_r: NDArray[np.float64]
    ols_slope: NDArray[np.float64]
    group_sd: NDArray[np.float64]
    slice_covariance: NDArray[np.float64]
    occupied_bins: NDArray[np.int64]
    effective_k: NDArray[np.int64]
    estimator_valid: NDArray[np.bool_]
    class_support: tuple[int, int] | None
    group_warnings: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class BarrierDiagnosticResult:
    """Paired unconditional vs barrier-selected scores, covariance shifts, and bootstrap ranks."""

    group_names: tuple[str, ...]
    center: float
    widths: NDArray[np.float64]
    weights: NDArray[np.float64] | None
    estimator: str
    units: str
    min_count: int
    n_boot: int
    unconditional: BarrierSliceMetrics
    slices: tuple[BarrierSliceMetrics, ...]
    q_slices: tuple[BarrierSliceMetrics, ...]
    q_provenance: DiagnosticProvenance | None
    delta_mi_unsigned: NDArray[np.float64]
    delta_mi_signed: NDArray[np.float64]
    delta_pearson_r: NDArray[np.float64]
    delta_ols_slope: NDArray[np.float64]
    sign_flips: NDArray[np.bool_]
    sd_ratio: NDArray[np.float64]
    offdiag_corr_shift: NDArray[np.float64]
    covariance_distortion: NDArray[np.float64]
    boot_uncond_ranks: NDArray[np.float64]
    boot_slice_ranks: NDArray[np.float64]
    boot_uncond_n_valid: NDArray[np.int64]
    boot_slice_n_valid: NDArray[np.int64]
    boot_rank_shift_n_valid: NDArray[np.int64]
    boot_uncond_mi_ci: NDArray[np.float64]
    boot_slice_mi_ci: NDArray[np.float64]
    boot_slice_r_ci: NDArray[np.float64]
    boot_rank_mean: NDArray[np.float64]
    boot_rank_std: NDArray[np.float64]
    boot_rank_ci: NDArray[np.float64]
    boot_rank_shift_mean: NDArray[np.float64]
    boot_rank_shift_se: NDArray[np.float64]
    path_ids: NDArray[np.int64]
    warnings: tuple[str, ...]
    provenance: DiagnosticProvenance


@dataclass(frozen=True)
class ScreenAndRankResult:
    """Calibrated screening, dispute flags, and perturbation priorities."""

    group_names: tuple[str, ...]
    unconditional_scores: NDArray[np.float64]
    selected_scores: NDArray[np.float64]
    signed_selected_scores: NDArray[np.float64]
    unconditional_ranks: NDArray[np.float64]
    selected_ranks: NDArray[np.float64]
    signed_selected_ranks: NDArray[np.float64]
    rank_shift: NDArray[np.float64]
    rank_shift_z: NDArray[np.float64]
    rank_instability: NDArray[np.float64]
    p_values: NDArray[np.float64] | None
    p_values_max_stat: NDArray[np.float64] | None
    n_null_valid: NDArray[np.int64] | None
    n_null_complete_rows: int | None
    associated_flags: NDArray[np.bool_] | None
    rank_flip_dispute: NDArray[np.bool_]
    collider_decoy_warning: NDArray[np.bool_]
    low_variance_warning: NDArray[np.bool_]
    zero_marginal_candidate: NDArray[np.bool_]
    uncertain_candidates: tuple[int, ...]
    retained_candidates: tuple[int, ...]
    perturbation_priority: NDArray[np.float64]
    perturbation_order: NDArray[np.int64]
    candidate_status: tuple[str, ...]
    top_k: int
    alpha: float
    warnings: tuple[str, ...]
    provenance: DiagnosticProvenance | None


def _default_group_names(
    n_groups: int, group_names: Sequence[str] | None
) -> tuple[str, ...]:
    if group_names is None:
        return tuple(f"G{g}" for g in range(n_groups))
    names = tuple(str(name) for name in group_names)
    if len(names) != n_groups:
        raise ValueError(
            f"group_names length ({len(names)}) must match n_groups ({n_groups})"
        )
    return names


def _validate_units(units: str) -> float:
    if units == "bits":
        return _NATS_TO_BITS
    if units == "nats":
        return 1.0
    raise ValueError(f"units must be 'bits' or 'nats', got {units!r}")


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, not bool")
    iv = index(value)
    if iv < 1:
        raise ValueError(f"{name} must be >= 1, got {iv}")
    return iv


def _normalize_group_indices(
    spec: int | Sequence[int], n_groups: int, name: str, *, allow_empty: bool = False
) -> tuple[int, ...]:
    if isinstance(spec, (bool, np.bool_)):
        raise TypeError(f"{name} must contain integer group indices, not bool")
    if isinstance(spec, (int, np.integer)):
        raw = [int(spec)]
    else:
        raw = []
        for item in spec:
            if isinstance(item, (bool, np.bool_)):
                raise TypeError(f"{name} must contain integer group indices, not bool")
            raw.append(index(item))
    if not raw and not allow_empty:
        raise ValueError(f"{name} must specify at least one group index")
    seen: set[int] = set()
    out: list[int] = []
    for idx in raw:
        if idx < 0 or idx >= n_groups:
            raise ValueError(
                f"{name} index {idx} is out of bounds for {n_groups} groups"
            )
        if idx in seen:
            raise ValueError(f"{name} contains duplicate index {idx}")
        seen.add(idx)
        out.append(idx)
    return tuple(out)


def _flatten_trajectories(
    X: NDArray[np.floating],
    path_id: Sequence[int] | NDArray[np.integer] | None,
    time_id: Sequence[int] | NDArray[np.integer] | None,
    mask: NDArray[np.bool_] | None,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.bool_],
    tuple[int, ...],
]:
    arr = np.asarray(_real_array(X, "X"), dtype=np.float64)
    if arr.ndim == 3:
        n_paths, n_time, n_groups = arr.shape
        if n_paths == 0 or n_time == 0 or n_groups == 0:
            raise ValueError("X must have non-zero size along all three axes")
        if path_id is None:
            pids = np.arange(n_paths, dtype=np.int64)
        else:
            pids = _integer_labels(path_id)
            if pids.ndim != 1 or pids.shape[0] != n_paths:
                raise ValueError(
                    f"path_id for 3D X must be 1D of length {n_paths}, got shape {pids.shape}"
                )
            if np.unique(pids).size != n_paths:
                raise ValueError("path_id for 3D X must contain unique path identifiers")
        p_flat = np.repeat(pids, n_time)

        if time_id is None:
            t_flat = np.tile(np.arange(n_time, dtype=np.int64), n_paths)
        else:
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

        if mask is None:
            m_flat = np.ones(n_paths * n_time, dtype=np.bool_)
        else:
            m_arr = _validate_bool_mask(mask, (n_paths, n_time), name="mask")
            m_flat = m_arr.reshape(-1)

        x_flat = np.ascontiguousarray(
            arr.reshape(n_paths * n_time, n_groups), dtype=np.float64
        )
        return x_flat, p_flat, t_flat, m_flat, (n_paths, n_time)

    if arr.ndim == 2:
        n_obs, n_groups = arr.shape
        if n_obs == 0 or n_groups == 0:
            raise ValueError("X must have non-zero size along both axes")
        if path_id is None:
            raise ValueError(
                "2D ragged input X requires explicit path_id to enforce within-path lag pairing"
            )
        p_flat = _integer_labels(path_id)
        if p_flat.ndim != 1 or p_flat.shape[0] != n_obs:
            raise ValueError(
                f"path_id for 2D X must be 1D of length {n_obs}, got shape {p_flat.shape}"
            )
        if time_id is None:
            # Verify contiguous runs per path_id and assign local 0..T_p-1 timestamps.
            t_flat = np.empty(n_obs, dtype=np.int64)
            seen_paths: set[int] = set()
            run_start = 0
            while run_start < n_obs:
                pid = int(p_flat[run_start])
                if pid in seen_paths:
                    raise ValueError(
                        f"Non-contiguous path_id {pid} without explicit time_id; "
                        "pass time_id to align interleaved trajectories."
                    )
                seen_paths.add(pid)
                run_end = run_start + 1
                while run_end < n_obs and int(p_flat[run_end]) == pid:
                    run_end += 1
                t_flat[run_start:run_end] = np.arange(
                    run_end - run_start, dtype=np.int64
                )
                run_start = run_end
        else:
            t_flat = _integer_labels(time_id)
            if t_flat.ndim != 1 or t_flat.shape[0] != n_obs:
                raise ValueError(
                    f"time_id for 2D X must be 1D of length {n_obs}, got shape {t_flat.shape}"
                )

        if mask is None:
            m_flat = np.ones(n_obs, dtype=np.bool_)
        else:
            m_flat = _validate_bool_mask(mask, (n_obs,), name="mask")

        x_flat = np.ascontiguousarray(arr, dtype=np.float64)
        return x_flat, p_flat, t_flat, m_flat, (n_obs,)

    raise ValueError(
        f"X must be 3D (n_paths, n_time, n_groups) or 2D (n_obs, n_groups), got shape {arr.shape}"
    )


def _build_within_path_pairs(
    p_flat: NDArray[np.int64],
    t_flat: NDArray[np.int64],
    m_flat: NDArray[np.bool_],
    lags: list[int],
    anchor_set: set[int] | None,
) -> tuple[
    list[NDArray[np.int64]],
    list[NDArray[np.int64]],
    list[NDArray[np.int64]],
    list[NDArray[np.int64]],
]:
    """Build strictly within-path (src_rows, dst_rows, pids, tids) for each lag."""
    path_maps: list[tuple[int, dict[int, int]]] = []
    path_lookup: dict[int, dict[int, int]] = {}
    for row_idx in range(p_flat.shape[0]):
        pid = int(p_flat[row_idx])
        tid = int(t_flat[row_idx])
        tmap = path_lookup.get(pid)
        if tmap is None:
            tmap = {}
            path_lookup[pid] = tmap
            path_maps.append((pid, tmap))
        if tid in tmap:
            raise ValueError(f"Duplicate time_id {tid} within path_id {pid}")
        tmap[tid] = row_idx

    src_by_lag: list[NDArray[np.int64]] = []
    dst_by_lag: list[NDArray[np.int64]] = []
    pid_by_lag: list[NDArray[np.int64]] = []
    tid_by_lag: list[NDArray[np.int64]] = []

    for lag in lags:
        s_rows: list[int] = []
        d_rows: list[int] = []
        pids: list[int] = []
        tids: list[int] = []
        for pid, tmap in path_maps:
            for tid in sorted(tmap):
                if anchor_set is not None and tid not in anchor_set:
                    continue
                dst_row = tmap.get(tid + lag)
                if dst_row is None:
                    continue
                src_row = tmap[tid]
                if not (m_flat[src_row] and m_flat[dst_row]):
                    continue
                s_rows.append(src_row)
                d_rows.append(dst_row)
                pids.append(pid)
                tids.append(tid)
        src_by_lag.append(np.asarray(s_rows, dtype=np.int64))
        dst_by_lag.append(np.asarray(d_rows, dtype=np.int64))
        pid_by_lag.append(np.asarray(pids, dtype=np.int64))
        tid_by_lag.append(np.asarray(tids, dtype=np.int64))

    return src_by_lag, dst_by_lag, pid_by_lag, tid_by_lag


def _count_2d_ties(x: NDArray[np.float64], y: NDArray[np.float64]) -> int:
    n = x.shape[0]
    if n <= 1:
        return 0
    pairs = np.column_stack((x, y))
    _, counts = np.unique(pairs, axis=0, return_counts=True)
    return int(np.sum(counts - 1))


def _ksg_mi_pair(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    *,
    k: int,
    jitter: float,
    seed: int,
    scale: float,
) -> tuple[float, str | None]:
    from ..knn.shannon import mutual_information

    if x.shape[0] <= k:
        return float("nan"), f"insufficient_samples ({x.shape[0]} <= k={k})"
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        return float("nan"), "non_finite_values"
    if _is_constant_1d(x):
        return float("nan"), "constant_source_column"
    if _is_constant_1d(y):
        return float("nan"), "constant_target_column"

    xy = np.vstack((x, y))
    if jitter > 0.0:
        rng = np.random.default_rng(seed)
        xy = xy + rng.normal(0.0, jitter, size=xy.shape)
    try:
        _, avg_nats = mutual_information((0,), (1,), k=k, data=xy, algorithm=1)
    except ValueError as exc:
        return float("nan"), f"ksg_failed: {exc}"
    return float(avg_nats) * scale, None


def _ksg_cmi_triple(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
    *,
    k: int,
    jitter: float,
    seed: int,
    scale: float,
) -> tuple[float, str | None]:
    from ..knn.shannon import conditional_mutual_information

    if x.shape[0] <= k:
        return float("nan"), f"insufficient_samples ({x.shape[0]} <= k={k})"
    if not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(z).all()):
        return float("nan"), "non_finite_values"
    if _is_constant_1d(x):
        return float("nan"), "constant_source_column"
    if _is_constant_1d(y):
        return float("nan"), "constant_target_column"

    # Drop zero-variance conditioning columns so they do not create singular ties.
    z_2d = np.atleast_2d(z)
    keep = ~(
        np.all(z_2d == z_2d[:, :1], axis=1) | (np.ptp(z_2d, axis=1) == 0.0)
    )
    z_use = z_2d[keep]
    if z_use.shape[0] > 0:
        mat = np.vstack((x[None, :], y[None, :], z_use))
        idxs_z = tuple(range(2, 2 + z_use.shape[0]))
    else:
        mat = np.vstack((x[None, :], y[None, :]))
        idxs_z = ()

    if jitter > 0.0:
        rng = np.random.default_rng(seed)
        mat = mat + rng.normal(0.0, jitter, size=mat.shape)

    try:
        _, avg_nats = conditional_mutual_information(
            (0,), (1,), idxs_z, k=k, data=mat
        )
    except ValueError as exc:
        return float("nan"), f"ksg_cmi_failed: {exc}"
    return float(avg_nats) * scale, None


def _finite_horizon_area(
    curves: NDArray[np.float64], lags: NDArray[np.int64]
) -> tuple[NDArray[np.float64], str | None]:
    pos_mask = lags > 0
    pos_lags = lags[pos_mask].astype(np.float64)
    n_groups = curves.shape[0]
    areas = np.full(n_groups, np.nan, dtype=np.float64)
    if pos_lags.size == 0:
        return areas, "no_positive_lags_for_finite_horizon_area"
    note: str | None = None
    if pos_lags.size == 1:
        note = "single_positive_lag_area_uses_unit_width"
        for g in range(n_groups):
            val = curves[g, pos_mask][0]
            if np.isfinite(val):
                areas[g] = float(val)
        return areas, note

    for g in range(n_groups):
        vals = curves[g, pos_mask]
        if np.all(np.isfinite(vals)):
            areas[g] = _trapezoid(vals, x=pos_lags)
    return areas, note


def mesoscale_drivers(
    X: NDArray[np.floating],
    *,
    readout: int | Sequence[int] | NDArray[np.floating],
    lags: Sequence[int],
    anchors: Sequence[int] | None = None,
    selected: Sequence[int] = (),
    k: int = 10,
    units: str = "bits",
    jitter: float = 1e-5,
    seed: int = 0,
    remainder_mode: str = "fixed_readout",
    path_id: Sequence[int] | NDArray[np.integer] | None = None,
    time_id: Sequence[int] | NDArray[np.integer] | None = None,
    mask: NDArray[np.bool_] | None = None,
    group_names: Sequence[str] | None = None,
    readout_label: str | None = None,
    action_spec: str | None = None,
    jitter_check_seed_offset: int = 9973,
) -> MesoscaleDriversResult:
    """Compute within-path mesoscale external MI, self-memory ablation, and CMI curves.

    Enforces strict within-path lag pairing so lag pairs never cross trajectory
    boundaries. Evaluates raw unclipped KSG estimates (plus non-negative clipped
    views), finite-horizon trapezoidal areas over positive lags (using a warned
    unit-width rectangle when only a single positive lag is supplied, and ``NaN``
    when no positive lag is supplied), tie counts, and two-seed jitter sensitivity.
    Lag-zero pairs where a source coincides with the readout are masked to ``NaN``
    to prevent singular continuous ``I(X; X)`` leakage.

    Parameters
    ----------
    X : NDArray[np.floating]
        Group trajectory array of shape ``(n_paths, n_time, n_groups)`` or ragged
        2D array of shape ``(n_obs, n_groups)`` paired with explicit ``path_id``.
    readout : int, Sequence[int], or NDArray[np.floating]
        Fixed external readout specified as a group index, sequence of group
        indices (averaged across columns), or an explicit array matching
        ``(n_paths, n_time)`` / ``(n_obs,)``.
    lags : Sequence[int]
        Non-empty strictly increasing sequence of non-negative integer lags.
    anchors : Sequence[int] or None, default=None
        Optional collection of integer anchor timestamps ``tau`` to include.
        When ``None``, uses all valid timestamps within each trajectory.
    selected : Sequence[int], default=()
        Group indices conditioned on when computing ``cmi_conditional``.
    k : int, default=10
        Nearest-neighbor count for KSG estimation.
    units : str, default="bits"
        Output information units, ``"bits"`` or ``"nats"``.
    jitter : float, default=1e-5
        Non-negative Gaussian jitter standard deviation applied after constant
        and tie diagnostics.
    seed : int, default=0
        Random seed for jitter.
    remainder_mode : str, default="fixed_readout"
        ``"fixed_readout"`` uses the exact same readout series for every group.
        ``"exclude_self"`` uses an exploratory candidate-varying remainder
        excluding each focal group ``g`` from the group-index ``readout``, sets
        ``candidate_varying_target=True``, and emits a warning.
    path_id : Sequence[int] or NDArray[np.integer] or None, default=None
        Trajectory identifiers (required for 2D ragged ``X``).
    time_id : Sequence[int] or NDArray[np.integer] or None, default=None
        Optional integer timestamps for exact within-path lag alignment.
    mask : NDArray[np.bool_] or None, default=None
        Optional boolean (or 0/1 integer) mask matching ``(n_paths, n_time)`` or
        ``(n_obs,)``. Floats or ``NaN`` entries are rejected.
    group_names : Sequence[str] or None, default=None
        Optional display names for the ``n_groups`` candidate groups.
    readout_label : str or None, default=None
        Optional provenance label for an external readout array. When omitted for
        an external array, a deterministic SHA-256 content digest is recorded so
        different external arrays cannot pass provenance compatibility checks.
    action_spec : str or None, default=None
        Optional action/dose provenance tag bound to the returned result.
    jitter_check_seed_offset : int, default=9973
        Positive seed offset used to compute two-seed jitter sensitivity.

    Returns
    -------
    result : MesoscaleDriversResult
        Typed diagnostic bundle with bound :class:`DiagnosticProvenance`.
    """
    x_flat, p_flat, t_flat, m_flat, time_shape = _flatten_trajectories(
        X, path_id, time_id, mask
    )
    n_groups = x_flat.shape[1]
    names = _default_group_names(n_groups, group_names)

    k_i = _validate_positive_int(k, "k")
    scale = _validate_units(units)
    jit = float(jitter)
    if not np.isfinite(jit) or jit < 0.0:
        raise ValueError(f"jitter must be finite and >= 0, got {jitter!r}")
    if remainder_mode not in ("fixed_readout", "exclude_self"):
        raise ValueError(
            f"remainder_mode must be 'fixed_readout' or 'exclude_self', got {remainder_mode!r}"
        )

    lag_list = _integer_lags(lags)
    if not lag_list:
        raise ValueError("lags must be a non-empty sequence of non-negative integers")
    if any(b <= a for a, b in zip(lag_list, lag_list[1:])):
        raise ValueError("lags must be strictly increasing without duplicates")
    lags_arr = np.asarray(lag_list, dtype=np.int64)

    anchor_set: set[int] | None = None
    if anchors is not None:
        anchor_arr = _integer_labels(anchors)
        if anchor_arr.ndim != 1 or anchor_arr.size == 0:
            raise ValueError("anchors must be a non-empty 1D sequence of integer timestamps")
        anchor_set = {int(v) for v in anchor_arr.tolist()}

    selected_tuple = _normalize_group_indices(
        selected, n_groups, "selected", allow_empty=True
    )

    # Resolve readout specification and distinct provenance identifier.
    readout_idxs: tuple[int, ...] | None = None
    readout_flat: NDArray[np.float64] | None = None
    readout_prov: tuple[int, ...] | str
    is_external_array = False
    if isinstance(readout, (int, np.integer)) and not isinstance(
        readout, (bool, np.bool_)
    ):
        readout_idxs = _normalize_group_indices(int(readout), n_groups, "readout")
        readout_flat = x_flat[:, readout_idxs[0]]
        readout_prov = readout_idxs
    elif isinstance(readout, np.ndarray) and (
        readout.shape == time_shape or readout.dtype.kind == "f"
    ):
        r_arr = np.asarray(_real_array(readout, "readout"), dtype=np.float64)
        if r_arr.shape != time_shape:
            raise ValueError(
                f"External readout array must have shape {time_shape}, got {r_arr.shape}"
            )
        readout_flat = np.ascontiguousarray(r_arr.reshape(-1), dtype=np.float64)
        is_external_array = True
        if readout_label is not None:
            readout_prov = f"external:{readout_label}"
        else:
            digest = hashlib.sha256(
                readout_flat.tobytes() + repr(time_shape).encode("ascii")
            ).hexdigest()[:16]
            readout_prov = f"external_sha256:{digest}"
    else:
        readout_idxs = _normalize_group_indices(readout, n_groups, "readout")
        readout_flat = np.mean(x_flat[:, list(readout_idxs)], axis=1)
        readout_prov = readout_idxs

    warn_list: list[str] = []
    candidate_varying = remainder_mode == "exclude_self"
    if candidate_varying:
        if is_external_array:
            raise ValueError(
                "remainder_mode='exclude_self' requires group-index readout, "
                "not an external readout array."
            )
        msg = (
            "remainder_mode='exclude_self' defines a candidate-varying target "
            "and does not correspond to a fixed set function; use "
            "remainder_mode='fixed_readout' for fixed-outcome comparisons."
        )
        warn_list.append(msg)
        warnings.warn(msg, UserWarning, stacklevel=2)

    # Identify groups belonging to (or identical to) the fixed readout.
    readout_member_groups = np.zeros(n_groups, dtype=np.bool_)
    if not candidate_varying:
        if readout_idxs is not None:
            for r_idx in readout_idxs:
                readout_member_groups[r_idx] = True
        elif readout_flat is not None:
            for g in range(n_groups):
                if np.array_equal(x_flat[:, g], readout_flat):
                    readout_member_groups[g] = True
        if np.any(readout_member_groups) and any(lag > 0 for lag in lag_list):
            member_names = [
                names[g] for g in np.flatnonzero(readout_member_groups)
            ]
            warn_list.append(
                f"readout_member_groups: {', '.join(member_names)} belong to the readout; "
                "positive-lag external MI reflects readout self-persistence"
            )

    src_by_lag, dst_by_lag, pid_by_lag, tid_by_lag = _build_within_path_pairs(
        p_flat, t_flat, m_flat, lag_list, anchor_set
    )

    n_lags = len(lag_list)
    mi_ext = np.full((n_groups, n_lags), np.nan, dtype=np.float64)
    mi_self = np.full((n_groups, n_lags), np.nan, dtype=np.float64)
    cmi_cond = np.full((n_groups, n_lags), np.nan, dtype=np.float64)
    jitter_sens = np.full((n_groups, n_lags), np.nan, dtype=np.float64)
    tie_counts = np.zeros((n_groups, n_lags), dtype=np.int64)
    valid_mask = np.zeros((n_groups, n_lags), dtype=np.bool_)
    constant_groups = np.zeros(n_groups, dtype=np.bool_)
    sample_counts = np.asarray([s.size for s in src_by_lag], dtype=np.int64)

    all_used_pids: list[NDArray[np.int64]] = []
    seed_offset = _validate_positive_int(
        jitter_check_seed_offset, "jitter_check_seed_offset"
    )

    for l_idx, lag in enumerate(lag_list):
        s_rows = src_by_lag[l_idx]
        d_rows = dst_by_lag[l_idx]
        if s_rows.size > 0:
            all_used_pids.append(pid_by_lag[l_idx])

        insufficient_lag = s_rows.size <= k_i
        if insufficient_lag:
            warn_list.append(
                f"lag {lag}: insufficient within-path pairs ({s_rows.size} <= k={k_i})"
            )

        z_sel = (
            x_flat[s_rows][:, list(selected_tuple)].T
            if (selected_tuple and not insufficient_lag)
            else np.empty((0, s_rows.size), dtype=np.float64)
        )

        for g in range(n_groups):
            if s_rows.size == 0:
                continue
            x_src = x_flat[s_rows, g]
            y_self = x_flat[d_rows, g]

            if candidate_varying:
                assert readout_idxs is not None
                other_cols = [idx for idx in readout_idxs if idx != g]
                if not other_cols:
                    warn_list.append(
                        f"group {names[g]} lag {lag}: exclude_self leaves empty remainder within readout"
                    )
                    continue
                y_ext = np.mean(x_flat[d_rows][:, other_cols], axis=1)
            else:
                assert readout_flat is not None
                y_ext = readout_flat[d_rows]

            if not (np.isfinite(x_src).all() and np.isfinite(y_ext).all()):
                warn_list.append(
                    f"group {names[g]} lag {lag}: non-finite values in aligned pairs"
                )
                continue

            # Always count ties before early returns so diagnostics stay accurate.
            tie_counts[g, l_idx] = _count_2d_ties(x_src, y_ext)

            if insufficient_lag:
                continue

            if _is_constant_1d(x_src):
                constant_groups[g] = True
                warn_list.append(
                    f"group {names[g]} lag {lag}: constant/zero-variance source column"
                )
                continue

            # Guard lag-zero I(X; X) leakage when source coincides with readout.
            coincides_at_lag0 = lag == 0 and (
                (not candidate_varying and readout_idxs == (g,))
                or np.array_equal(x_src, y_ext)
            )
            if coincides_at_lag0:
                warn_list.append(
                    f"group {names[g]} lag 0: source coincides with readout "
                    "(singular continuous I(X; X) undefined)"
                )
                mi_ext[g, l_idx] = float("nan")
                cmi_cond[g, l_idx] = float("nan")
                mi_self[g, l_idx] = float("nan")
                continue

            seed_1 = int(seed) + 1009 * g + 31 * l_idx
            val_ext, err_ext = _ksg_mi_pair(
                x_src, y_ext, k=k_i, jitter=jit, seed=seed_1, scale=scale
            )
            if err_ext is not None:
                warn_list.append(f"group {names[g]} lag {lag} external MI: {err_ext}")
            else:
                mi_ext[g, l_idx] = val_ext
                valid_mask[g, l_idx] = True
                if jit > 0.0:
                    val_ext_2, err_ext_2 = _ksg_mi_pair(
                        x_src,
                        y_ext,
                        k=k_i,
                        jitter=jit,
                        seed=seed_1 + seed_offset,
                        scale=scale,
                    )
                    if err_ext_2 is None and np.isfinite(val_ext_2):
                        jitter_sens[g, l_idx] = abs(val_ext - val_ext_2)
                else:
                    jitter_sens[g, l_idx] = 0.0

            # Self-memory ablation: undefined at lag 0 for continuous variables.
            if lag == 0:
                mi_self[g, l_idx] = float("nan")
            else:
                val_self, err_self = _ksg_mi_pair(
                    x_src, y_self, k=k_i, jitter=jit, seed=seed_1 + 17, scale=scale
                )
                if err_self is not None:
                    warn_list.append(f"group {names[g]} lag {lag} self MI: {err_self}")
                else:
                    mi_self[g, l_idx] = val_self

            # Conditional MI given selected groups at anchor time tau.
            if not selected_tuple:
                cmi_cond[g, l_idx] = mi_ext[g, l_idx]
            elif g in selected_tuple:
                cmi_cond[g, l_idx] = 0.0 if valid_mask[g, l_idx] else float("nan")
            else:
                val_cmi, err_cmi = _ksg_cmi_triple(
                    x_src,
                    y_ext,
                    z_sel,
                    k=k_i,
                    jitter=jit,
                    seed=seed_1 + 53,
                    scale=scale,
                )
                if err_cmi is not None:
                    warn_list.append(
                        f"group {names[g]} lag {lag} conditional MI: {err_cmi}"
                    )
                else:
                    cmi_cond[g, l_idx] = val_cmi

    mi_ext_clipped = np.where(np.isfinite(mi_ext), np.maximum(0.0, mi_ext), np.nan)
    mi_self_clipped = np.where(np.isfinite(mi_self), np.maximum(0.0, mi_self), np.nan)
    cmi_cond_clipped = np.where(
        np.isfinite(cmi_cond), np.maximum(0.0, cmi_cond), np.nan
    )

    area_ext, area_note = _finite_horizon_area(mi_ext, lags_arr)
    if area_note is not None:
        warn_list.append(area_note)
    area_ext_clipped, _ = _finite_horizon_area(mi_ext_clipped, lags_arr)
    area_self, _ = _finite_horizon_area(mi_self, lags_arr)
    area_cond, _ = _finite_horizon_area(cmi_cond, lags_arr)

    with np.errstate(divide="ignore", invalid="ignore"):
        self_to_ext_curve = np.where(
            np.isfinite(mi_self) & np.isfinite(mi_ext) & (mi_ext > 0.0),
            mi_self / mi_ext,
            np.nan,
        )
        self_to_ext_ratio = np.where(
            np.isfinite(area_self) & np.isfinite(area_ext) & (area_ext > 0.0),
            area_self / area_ext,
            np.nan,
        )

    jitter_sens_max = np.full(n_groups, np.nan, dtype=np.float64)
    for g in range(n_groups):
        row = jitter_sens[g]
        if np.any(np.isfinite(row)):
            jitter_sens_max[g] = float(np.nanmax(row))

    unique_pids = (
        np.unique(np.concatenate(all_used_pids))
        if all_used_pids
        else np.empty(0, dtype=np.int64)
    )

    pos_lags = tuple(int(v) for v in lags_arr[lags_arr > 0].tolist())
    provenance = DiagnosticProvenance(
        readout=readout_prov,
        horizon=pos_lags if pos_lags else tuple(int(v) for v in lags_arr.tolist()),
        units=units,
        estimator="ksg",
        fate_name="continuous_readout",
        selector_name=remainder_mode,
        action_spec=action_spec,
        candidate_varying_target=candidate_varying,
    )

    return MesoscaleDriversResult(
        group_names=names,
        lags=lags_arr,
        mi_external=mi_ext,
        mi_external_clipped=mi_ext_clipped,
        mi_self=mi_self,
        mi_self_clipped=mi_self_clipped,
        cmi_conditional=cmi_cond,
        cmi_conditional_clipped=cmi_cond_clipped,
        self_to_external_ratio=self_to_ext_ratio,
        self_to_external_curve=self_to_ext_curve,
        area_external=area_ext,
        area_external_clipped=area_ext_clipped,
        area_self=area_self,
        area_conditional=area_cond,
        sample_counts=sample_counts,
        tie_counts=tie_counts,
        valid_mask=valid_mask,
        constant_groups=constant_groups,
        readout_member_groups=readout_member_groups,
        jitter_sensitivity=jitter_sens,
        jitter_sensitivity_max=jitter_sens_max,
        selected=selected_tuple,
        remainder_mode=remainder_mode,
        candidate_varying_target=candidate_varying,
        units=units,
        path_ids=unique_pids,
        anchor_path_ids_by_lag=tuple(pid_by_lag),
        anchor_time_ids_by_lag=tuple(tid_by_lag),
        warnings=tuple(dict.fromkeys(warn_list)),
        provenance=provenance,
    )


def _discrete_mi_binary_1d(
    x: NDArray[np.float64],
    y_bin: NDArray[np.int64],
    *,
    n_bins: int,
    units: str,
) -> tuple[float, float, int, tuple[int, int], tuple[str, ...]]:
    """Miller-Madow bias-corrected discrete MI between x and binary y_bin.

    Follows the E5 occupied-cell convention:

    - When ``2 <= len(unique(x)) <= n_bins``, exact distinct values define the
      discrete categories without quantile edge collapse.
    - Otherwise, ``n_bins`` quantile edges are deduplicated before digitizing.
    - The finite-sample bias term ``max(0, k_xy - k_x - k_y + 1) / (2 * N * ln 2)``
      is floored at zero (matching E5 Table 2, so perfectly balanced deterministic
      binary data at finite ``N`` yields ``1.0`` bit rather than ``1 + 1/(2 N ln 2)``).
    - Both the raw unclipped estimate (which can be negative in finite samples)
      and the non-negative clipped view are returned.
    """
    n = int(x.shape[0])
    n1 = int(np.sum(y_bin == 1))
    n0 = n - n1
    support = (n0, n1)
    if n0 == 0 or n1 == 0:
        return (
            float("nan"),
            float("nan"),
            0,
            support,
            ("degenerate_fate_single_class",),
        )

    if _is_constant_1d(x):
        return (
            float("nan"),
            float("nan"),
            1,
            support,
            ("constant_column",),
        )

    uniq = np.unique(x)
    if uniq.size <= n_bins:
        bx = np.searchsorted(uniq, x)
        nb = int(uniq.size)
    else:
        qs = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.unique(np.quantile(x, qs))
        if edges.size < 3:
            return (
                float("nan"),
                float("nan"),
                int(max(edges.size - 1, 0)),
                support,
                ("collapsed_quantile_bins",),
            )
        edges = edges.copy()
        edges[0] -= 1e-9
        edges[-1] += 1e-9
        nb = int(edges.size - 1)
        bx = np.clip(np.digitize(x, edges) - 1, 0, nb - 1)

    joint = np.bincount(bx * 2 + y_bin, minlength=2 * nb).reshape(nb, 2).astype(
        np.float64
    )
    px = joint.sum(axis=1)
    py = joint.sum(axis=0)
    p_xy = joint / float(n)
    p_x = px / float(n)
    p_y = py / float(n)
    nz = p_xy > 0.0
    denom = p_x[:, None] * p_y[None, :]
    mi_plugin_bits = float(np.sum(p_xy[nz] * np.log2(p_xy[nz] / denom[nz])))

    k_xy = int(np.sum(joint > 0.0))
    k_x = int(np.sum(px > 0.0))
    k_y = int(np.sum(py > 0.0))
    bias_bits = max(0, k_xy - k_x - k_y + 1) / (2.0 * float(n) * float(np.log(2.0)))
    raw_bits = mi_plugin_bits - bias_bits
    scale = 1.0 if units == "bits" else _BITS_TO_NATS
    raw = raw_bits * scale
    clipped = max(0.0, raw_bits) * scale
    return raw, clipped, k_x, support, ()


def _mixed_knn_mi_1d(
    x: NDArray[np.float64],
    y_bin: NDArray[np.int64],
    *,
    k: int,
    jitter: float,
    seed: int,
    units: str,
) -> tuple[float, float, int, tuple[int, int], tuple[str, ...]]:
    from ..mixed.shannon import mutual_information as mixed_mi

    n = int(x.shape[0])
    n1 = int(np.sum(y_bin == 1))
    n0 = n - n1
    support = (n0, n1)
    if n0 < 2 or n1 < 2:
        return (
            float("nan"),
            float("nan"),
            -1,
            support,
            (f"insufficient_class_support: n0={n0}, n1={n1}",),
        )
    if _is_constant_1d(x):
        return float("nan"), float("nan"), -1, support, ("constant_column",)

    x_use = x.copy()
    if jitter > 0.0:
        rng = np.random.default_rng(seed)
        x_use = x_use + rng.normal(0.0, jitter, size=x_use.shape)
    k_eff = min(k, min(n0, n1) - 1)
    warns: list[str] = []
    if k_eff < k:
        warns.append(f"mixed_knn_reduced_k: effective_k={k_eff} < requested k={k}")
    try:
        _, avg_nats = mixed_mi(
            y_bin[None, :], x_use[None, :], continuous_estimator="knn", k=k_eff
        )
    except ValueError as exc:
        warns.append(f"mixed_knn_failed: {exc}")
        return float("nan"), float("nan"), k_eff, support, tuple(warns)
    scale = _NATS_TO_BITS if units == "bits" else 1.0
    raw = float(avg_nats) * scale
    return raw, max(0.0, raw), k_eff, support, tuple(warns)


def _rank_desc(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """1-based descending average ranks over finite entries; nonfinite entries stay NaN."""
    n = values.shape[0]
    ranks = np.full(n, np.nan, dtype=np.float64)
    finite = np.isfinite(values)
    idx_fin = np.flatnonzero(finite)
    if idx_fin.size == 0:
        return ranks
    vals = values[idx_fin]
    order = np.argsort(-vals, kind="mergesort")
    sorted_vals = vals[order]
    i = 0
    while i < sorted_vals.size:
        j = i + 1
        while j < sorted_vals.size and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (float(i + 1) + float(j))
        ranks[idx_fin[order[i:j]]] = avg_rank
        i = j
    return ranks


def _corr_from_cov(cov: NDArray[np.float64]) -> NDArray[np.float64]:
    sd = np.sqrt(np.maximum(np.diag(cov), 0.0))
    denom = np.outer(sd, sd)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.where(denom > 0.0, cov / denom, np.nan)
    np.fill_diagonal(corr, np.where(sd > 0.0, 1.0, np.nan))
    return corr


def _exact_cov_and_sd(
    X_slice: NDArray[np.float64], const_cols: NDArray[np.bool_]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute sample covariance and SD with exact zero rows/cols for constant columns."""
    cov_mat = np.atleast_2d(np.cov(X_slice, rowvar=False, ddof=1)).astype(np.float64)
    if np.any(const_cols):
        cov_mat[const_cols, :] = 0.0
        cov_mat[:, const_cols] = 0.0
    sd_vec = np.sqrt(np.maximum(np.diag(cov_mat), 0.0))
    sd_vec[const_cols] = 0.0
    return cov_mat, sd_vec


def _evaluate_barrier_slice(
    X_slice: NDArray[np.float64],
    fate_slice: NDArray[np.float64],
    fate_bin_slice: NDArray[np.int64] | None,
    mask: NDArray[np.bool_],
    n_paths: int,
    *,
    label: str,
    width: float | None,
    estimator: str,
    n_bins: int,
    min_count: int,
    k: int,
    units: str,
    jitter: float,
    seed: int,
) -> BarrierSliceMetrics:
    n_samples, n_groups = X_slice.shape
    nan_g = np.full(n_groups, np.nan, dtype=np.float64)
    nan_cov = np.full((n_groups, n_groups), np.nan, dtype=np.float64)
    neg_bins = np.full(n_groups, -1, dtype=np.int64)
    neg_k = np.full(n_groups, -1, dtype=np.int64)
    false_g = np.zeros(n_groups, dtype=np.bool_)

    class_support: tuple[int, int] | None = None
    if fate_bin_slice is not None:
        n1 = int(np.sum(fate_bin_slice == 1))
        class_support = (int(n_samples - n1), n1)

    if n_samples < min_count:
        reason = f"insufficient_slice_count: {n_samples} < min_count={min_count}"
        return BarrierSliceMetrics(
            label=label,
            width=width,
            mask=mask,
            count=n_samples,
            n_paths=n_paths,
            valid=False,
            reason=reason,
            mi_unsigned=nan_g.copy(),
            mi_unsigned_clipped=nan_g.copy(),
            mi_signed=nan_g.copy(),
            pearson_r=nan_g.copy(),
            ols_slope=nan_g.copy(),
            group_sd=nan_g.copy(),
            slice_covariance=nan_cov,
            occupied_bins=neg_bins,
            effective_k=neg_k,
            estimator_valid=false_g,
            class_support=class_support,
            group_warnings=tuple((reason,) for _ in range(n_groups)),
        )

    const_cols = _is_constant_columns(X_slice)
    cov_mat, sd_vec = _exact_cov_and_sd(X_slice, const_cols)

    if (
        fate_bin_slice is not None
        and class_support is not None
        and (class_support[0] == 0 or class_support[1] == 0)
    ):
        reason = f"degenerate_fate_single_class: class_support={class_support}"
        return BarrierSliceMetrics(
            label=label,
            width=width,
            mask=mask,
            count=n_samples,
            n_paths=n_paths,
            valid=False,
            reason=reason,
            mi_unsigned=nan_g.copy(),
            mi_unsigned_clipped=nan_g.copy(),
            mi_signed=nan_g.copy(),
            pearson_r=nan_g.copy(),
            ols_slope=nan_g.copy(),
            group_sd=sd_vec,
            slice_covariance=cov_mat,
            occupied_bins=neg_bins,
            effective_k=neg_k,
            estimator_valid=false_g,
            class_support=class_support,
            group_warnings=tuple((reason,) for _ in range(n_groups)),
        )

    if _is_constant_1d(fate_slice):
        reason = "degenerate_constant_fate"
        return BarrierSliceMetrics(
            label=label,
            width=width,
            mask=mask,
            count=n_samples,
            n_paths=n_paths,
            valid=False,
            reason=reason,
            mi_unsigned=nan_g.copy(),
            mi_unsigned_clipped=nan_g.copy(),
            mi_signed=nan_g.copy(),
            pearson_r=nan_g.copy(),
            ols_slope=nan_g.copy(),
            group_sd=sd_vec,
            slice_covariance=cov_mat,
            occupied_bins=neg_bins,
            effective_k=neg_k,
            estimator_valid=false_g,
            class_support=class_support,
            group_warnings=tuple((reason,) for _ in range(n_groups)),
        )

    # Vectorized Pearson r and univariate OLS slope; exact constant columns stay NaN.
    x_mean = np.mean(X_slice, axis=0)
    y_mean = float(np.mean(fate_slice))
    xc = X_slice - x_mean[None, :]
    yc = fate_slice - y_mean
    var_x = np.mean(xc * xc, axis=0)
    var_y = float(np.mean(yc * yc))
    cov_xy = np.mean(xc * yc[:, None], axis=0)

    pearson_r = np.full(n_groups, np.nan, dtype=np.float64)
    ols_slope = np.full(n_groups, np.nan, dtype=np.float64)
    if var_y > 0.0:
        good_x = (~const_cols) & (var_x > 0.0)
        pearson_r[good_x] = cov_xy[good_x] / np.sqrt(var_x[good_x] * var_y)
        ols_slope[good_x] = cov_xy[good_x] / var_x[good_x]

    mi_u = np.full(n_groups, np.nan, dtype=np.float64)
    mi_uc = np.full(n_groups, np.nan, dtype=np.float64)
    mi_s = np.full(n_groups, np.nan, dtype=np.float64)
    occ_bins = np.full(n_groups, -1, dtype=np.int64)
    eff_k = np.full(n_groups, -1, dtype=np.int64)
    est_valid = np.zeros(n_groups, dtype=np.bool_)
    g_warns: list[tuple[str, ...]] = []
    scale = _NATS_TO_BITS if units == "bits" else 1.0

    for g in range(n_groups):
        xg = X_slice[:, g]
        if estimator == "binary_bins":
            assert fate_bin_slice is not None
            raw, clipped, k_x, _, w = _discrete_mi_binary_1d(
                xg, fate_bin_slice, n_bins=n_bins, units=units
            )
            mi_u[g] = raw
            mi_uc[g] = clipped
            occ_bins[g] = k_x
            g_warns.append(w)
        elif estimator == "mixed_knn":
            assert fate_bin_slice is not None
            raw, clipped, k_eff_g, _, w = _mixed_knn_mi_1d(
                xg,
                fate_bin_slice,
                k=k,
                jitter=jitter,
                seed=seed + 13 * g,
                units=units,
            )
            mi_u[g] = raw
            mi_uc[g] = clipped
            eff_k[g] = k_eff_g
            g_warns.append(w)
        else:
            raw, err = _ksg_mi_pair(
                xg,
                fate_slice,
                k=k,
                jitter=jitter,
                seed=seed + 13 * g,
                scale=scale,
            )
            mi_u[g] = raw
            mi_uc[g] = max(0.0, raw) if np.isfinite(raw) else float("nan")
            eff_k[g] = k if (n_samples > k and err is None) else -1
            g_warns.append((err,) if err is not None else ())

        if np.isfinite(mi_u[g]):
            est_valid[g] = True
            if np.isfinite(pearson_r[g]):
                mi_s[g] = float(np.sign(pearson_r[g])) * mi_u[g]

    slice_valid = bool(np.any(est_valid))
    slice_reason: str | None = None
    if not slice_valid:
        first_warn = next((w[0] for w in g_warns if w), "estimator_failed")
        slice_reason = f"all_group_estimators_failed: {first_warn}"

    return BarrierSliceMetrics(
        label=label,
        width=width,
        mask=mask,
        count=n_samples,
        n_paths=n_paths,
        valid=slice_valid,
        reason=slice_reason,
        mi_unsigned=mi_u,
        mi_unsigned_clipped=mi_uc,
        mi_signed=mi_s,
        pearson_r=pearson_r,
        ols_slope=ols_slope,
        group_sd=sd_vec,
        slice_covariance=cov_mat,
        occupied_bins=occ_bins,
        effective_k=eff_k,
        estimator_valid=est_valid,
        class_support=class_support,
        group_warnings=tuple(g_warns),
    )


def _quick_slice_mi_and_r(
    X_slice: NDArray[np.float64],
    fate_slice: NDArray[np.float64],
    fate_bin_slice: NDArray[np.int64] | None,
    *,
    estimator: str,
    n_bins: int,
    min_count: int,
    k: int,
    units: str,
    jitter: float,
    seed: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Lightweight MI + Pearson r evaluator for trajectory bootstrap replicates."""
    n_samples, n_groups = X_slice.shape
    nan_g = np.full(n_groups, np.nan, dtype=np.float64)
    if n_samples < min_count:
        return nan_g, nan_g.copy()
    if fate_bin_slice is not None:
        n1 = int(np.sum(fate_bin_slice == 1))
        if n1 == 0 or n1 == n_samples:
            return nan_g, nan_g.copy()
    elif _is_constant_1d(fate_slice):
        return nan_g, nan_g.copy()

    const_cols = _is_constant_columns(X_slice)
    xc = X_slice - np.mean(X_slice, axis=0, keepdims=True)
    yc = fate_slice - float(np.mean(fate_slice))
    var_x = np.mean(xc * xc, axis=0)
    var_y = float(np.mean(yc * yc))
    cov_xy = np.mean(xc * yc[:, None], axis=0)
    r_vec = np.full(n_groups, np.nan, dtype=np.float64)
    if var_y > 0.0:
        good_x = (~const_cols) & (var_x > 0.0)
        r_vec[good_x] = cov_xy[good_x] / np.sqrt(var_x[good_x] * var_y)

    mi_vec = np.full(n_groups, np.nan, dtype=np.float64)
    scale = _NATS_TO_BITS if units == "bits" else 1.0
    for g in range(n_groups):
        if const_cols[g]:
            continue
        xg = X_slice[:, g]
        if estimator == "binary_bins":
            assert fate_bin_slice is not None
            raw, _, _, _, _ = _discrete_mi_binary_1d(
                xg, fate_bin_slice, n_bins=n_bins, units=units
            )
            mi_vec[g] = raw
        elif estimator == "mixed_knn":
            assert fate_bin_slice is not None
            raw, _, _, _, _ = _mixed_knn_mi_1d(
                xg,
                fate_bin_slice,
                k=k,
                jitter=jitter,
                seed=seed + 13 * g,
                units=units,
            )
            mi_vec[g] = raw
        else:
            raw, _ = _ksg_mi_pair(
                xg,
                fate_slice,
                k=k,
                jitter=jitter,
                seed=seed + 13 * g,
                scale=scale,
            )
            mi_vec[g] = raw
    return mi_vec, r_vec


def barrier_diagnostic(
    X0: NDArray[np.floating],
    fate: NDArray[np.floating] | NDArray[np.integer],
    *,
    path_id: Sequence[int] | NDArray[np.integer],
    coordinate: NDArray[np.floating],
    center: float,
    widths: Sequence[float],
    weights: Sequence[float] | NDArray[np.floating] | None = None,
    q_select: NDArray[np.floating] | None = None,
    q_center: float = 0.5,
    q_widths: Sequence[float] | None = None,
    estimator: str = "binary_bins",
    n_bins: int = 8,
    n_boot: int = 200,
    min_count: int = 40,
    k: int = 10,
    units: str = "bits",
    jitter: float = 1e-6,
    seed: int = 0,
    group_names: Sequence[str] | None = None,
    fate_name: str = "fate",
    selector_name: str = "coordinate_band",
    horizon: float | None = None,
    action_spec: str | None = None,
) -> BarrierDiagnosticResult:
    """Compare unconditional vs barrier-selected scores on a common outcome and estimator.

    Evaluates unconditional scores alongside each barrier slice
    ``|coordinate - center| <= w`` (and optional estimated-committor bands
    ``|q_select - q_center| <= qw`` with strictly separate provenance). Exposes
    unsigned MI, signed MI, Pearson ``r``, univariate OLS slope, within-slice
    covariance ``K_B``, per-group SDs, sign flips, covariance distortion,
    missing-support reasons (never silent zeros), and trajectory-level block
    bootstrap rank distributions.

    Parameters
    ----------
    X0 : NDArray[np.floating]
        Pre-outcome group states of shape ``(n_samples, n_groups)``.
    fate : NDArray[np.floating] or NDArray[np.integer]
        1D outcome array of shape ``(n_samples,)``. Must be binary in ``{0, 1}``
        for ``estimator="binary_bins"`` and ``"mixed_knn"``, or continuous for
        ``estimator="knn"``.
    path_id : Sequence[int] or NDArray[np.integer]
        1D trajectory identifiers of shape ``(n_samples,)`` used for whole-path
        block bootstrapping.
    coordinate : NDArray[np.floating]
        1D reaction/barrier coordinate of shape ``(n_samples,)``.
    center : float
        Barrier center value for ``|coordinate - center| <= w``.
    widths : Sequence[float]
        Positive half-widths defining the barrier slices.
    weights : Sequence[float] or NDArray[np.floating] or None, default=None
        Optional group weights of shape ``(n_groups,)`` recorded in provenance
        (for example, equal group weights versus size-weighted coordinates).
    q_select : NDArray[np.floating] or None, default=None
        Optional 1D estimated-committor selector of shape ``(n_samples,)`` kept
        strictly separate from ``fate`` provenance.
    q_center : float, default=0.5
        Center value for optional ``q_select`` bands.
    q_widths : Sequence[float] or None, default=None
        Positive half-widths for ``q_select`` bands (defaults to ``widths``).
    estimator : str, default="binary_bins"
        Score estimator: ``"binary_bins"`` (E5 occupied-cell Miller-Madow
        discrete MI with exact-category binning when unique values <= ``n_bins``,
        quantile unique-edge binning otherwise, and bias term floored at zero),
        ``"mixed_knn"`` (via ``nthwise.mixed``), or ``"knn"`` (continuous
        KSG via ``nthwise.knn``).
    n_bins : int, default=8
        Number of quantile bins for ``estimator="binary_bins"``.
    n_boot : int, default=200
        Number of trajectory-level block bootstrap replicates (``>= 0``).
    min_count : int, default=40
        Minimum number of states required in a slice; smaller slices return
        ``NaN`` with an explicit reason string rather than silent zeros.
    k : int, default=10
        Nearest-neighbor count for ``"mixed_knn"`` or ``"knn"``.
    units : str, default="bits"
        Output information units, ``"bits"`` or ``"nats"``.
    jitter : float, default=1e-6
        Non-negative jitter SD for continuous/mixed KNN estimators.
    seed : int, default=0
        Random seed for bootstrap resampling and optional KNN jitter.
    group_names : Sequence[str] or None, default=None
        Optional display names for the ``n_groups`` candidate groups.
    fate_name : str, default="fate"
        Outcome provenance label bound to the result.
    selector_name : str, default="coordinate_band"
        Selector provenance label for the coordinate slices.
    horizon : int or float or None, default=None
        Optional outcome horizon bound to provenance.
    action_spec : str or None, default=None
        Optional action/dose provenance tag bound to the result.

    Returns
    -------
    result : BarrierDiagnosticResult
        Typed barrier diagnostic bundle with paired deltas, slice covariances,
        and trajectory-level bootstrap intervals.
    """
    x_arr = np.asarray(_real_array(X0, "X0"), dtype=np.float64)
    if x_arr.ndim != 2 or x_arr.shape[0] == 0 or x_arr.shape[1] == 0:
        raise ValueError(
            f"X0 must be a non-empty 2D array of shape (n_samples, n_groups), got {x_arr.shape}"
        )
    if not np.isfinite(x_arr).all():
        raise ValueError("X0 must contain only finite real values")
    n_samples, n_groups = x_arr.shape
    names = _default_group_names(n_groups, group_names)

    fate_arr = np.asarray(_real_array(fate, "fate"), dtype=np.float64)
    if fate_arr.ndim != 1 or fate_arr.shape[0] != n_samples:
        raise ValueError(
            f"fate must be 1D of length {n_samples}, got shape {fate_arr.shape}"
        )
    if not np.isfinite(fate_arr).all():
        raise ValueError("fate must contain only finite real values")

    pids = _integer_labels(path_id)
    if pids.ndim != 1 or pids.shape[0] != n_samples:
        raise ValueError(
            f"path_id must be 1D of length {n_samples}, got shape {pids.shape}"
        )

    coord = np.asarray(_real_array(coordinate, "coordinate"), dtype=np.float64)
    if coord.ndim != 1 or coord.shape[0] != n_samples:
        raise ValueError(
            f"coordinate must be 1D of length {n_samples}, got shape {coord.shape}"
        )
    if not np.isfinite(coord).all():
        raise ValueError("coordinate must contain only finite real values")

    center_f = float(center)
    if not np.isfinite(center_f):
        raise ValueError(f"center must be finite, got {center!r}")

    widths_arr = np.asarray(_real_array(widths, "widths"), dtype=np.float64)
    if widths_arr.ndim != 1 or widths_arr.size == 0:
        raise ValueError("widths must be a non-empty 1D sequence of positive numbers")
    if not np.isfinite(widths_arr).all() or np.any(widths_arr <= 0.0):
        raise ValueError("All widths must be finite and strictly positive")

    weights_arr: NDArray[np.float64] | None = None
    if weights is not None:
        weights_arr = np.asarray(_real_array(weights, "weights"), dtype=np.float64)
        if weights_arr.ndim != 1 or weights_arr.shape[0] != n_groups:
            raise ValueError(
                f"weights must be 1D of length {n_groups}, got shape {weights_arr.shape}"
            )
        if not np.isfinite(weights_arr).all():
            raise ValueError("weights must contain only finite real values")

    if estimator not in ("binary_bins", "mixed_knn", "knn"):
        raise ValueError(
            f"estimator must be 'binary_bins', 'mixed_knn', or 'knn', got {estimator!r}"
        )
    _validate_units(units)
    n_bins_i = _validate_positive_int(n_bins, "n_bins")
    if n_bins_i < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins_i}")
    min_count_i = _validate_positive_int(min_count, "min_count")
    if min_count_i < 2:
        raise ValueError(f"min_count must be >= 2, got {min_count_i}")
    if isinstance(n_boot, (bool, np.bool_)):
        raise TypeError("n_boot must be an integer >= 0, not bool")
    n_boot_i = index(n_boot)
    if n_boot_i < 0:
        raise ValueError(f"n_boot must be >= 0, got {n_boot_i}")
    k_i = _validate_positive_int(k, "k")
    jit = float(jitter)
    if not np.isfinite(jit) or jit < 0.0:
        raise ValueError(f"jitter must be finite and >= 0, got {jitter!r}")

    fate_bin: NDArray[np.int64] | None = None
    if estimator in ("binary_bins", "mixed_knn"):
        is_binary = np.all((fate_arr == 0.0) | (fate_arr == 1.0))
        if not is_binary:
            raise ValueError(
                f"estimator={estimator!r} requires binary fate values in {{0, 1}}; "
                "use estimator='knn' for continuous outcomes."
            )
        fate_bin = fate_arr.astype(np.int64)

    warn_list: list[str] = []

    q_arr: NDArray[np.float64] | None = None
    q_widths_arr: NDArray[np.float64] | None = None
    q_center_f = float(q_center)
    if q_select is not None:
        if not np.isfinite(q_center_f):
            raise ValueError(f"q_center must be finite, got {q_center!r}")
        q_arr = np.asarray(_real_array(q_select, "q_select"), dtype=np.float64)
        if q_arr.ndim != 1 or q_arr.shape[0] != n_samples:
            raise ValueError(
                f"q_select must be 1D of length {n_samples}, got shape {q_arr.shape}"
            )
        if not np.isfinite(q_arr).all():
            raise ValueError("q_select must contain only finite real values")
        if np.array_equal(q_arr, fate_arr):
            warn_list.append(
                "q_select_equals_fate: selector array is identical to fate; ensure independent provenance"
            )
        q_widths_arr = (
            widths_arr
            if q_widths is None
            else np.asarray(_real_array(q_widths, "q_widths"), dtype=np.float64)
        )
        if q_widths_arr.ndim != 1 or q_widths_arr.size == 0:
            raise ValueError("q_widths must be a non-empty 1D sequence of positive numbers")
        if not np.isfinite(q_widths_arr).all() or np.any(q_widths_arr <= 0.0):
            raise ValueError("All q_widths must be finite and strictly positive")

    unique_pids = np.unique(pids)
    uncond_mask = np.ones(n_samples, dtype=np.bool_)
    uncond = _evaluate_barrier_slice(
        x_arr,
        fate_arr,
        fate_bin,
        uncond_mask,
        int(unique_pids.size),
        label="unconditional",
        width=None,
        estimator=estimator,
        n_bins=n_bins_i,
        min_count=min_count_i,
        k=k_i,
        units=units,
        jitter=jit,
        seed=int(seed),
    )
    if not uncond.valid and uncond.reason is not None:
        warn_list.append(f"unconditional: {uncond.reason}")

    abs_dev = np.abs(coord - center_f)
    slices_list: list[BarrierSliceMetrics] = []
    n_widths = int(widths_arr.size)

    delta_mi_u = np.full((n_widths, n_groups), np.nan, dtype=np.float64)
    delta_mi_s = np.full((n_widths, n_groups), np.nan, dtype=np.float64)
    delta_r = np.full((n_widths, n_groups), np.nan, dtype=np.float64)
    delta_slope = np.full((n_widths, n_groups), np.nan, dtype=np.float64)
    sign_flips = np.zeros((n_widths, n_groups), dtype=np.bool_)
    sd_ratio = np.full((n_widths, n_groups), np.nan, dtype=np.float64)
    offdiag_corr_shift = np.full((n_widths, n_groups), np.nan, dtype=np.float64)
    cov_distortion = np.full(n_widths, np.nan, dtype=np.float64)

    uncond_corr = (
        _corr_from_cov(uncond.slice_covariance)
        if np.all(np.isfinite(np.diag(uncond.slice_covariance)))
        else np.full((n_groups, n_groups), np.nan, dtype=np.float64)
    )

    for w_idx, w_val in enumerate(widths_arr.tolist()):
        mask_w = abs_dev <= w_val
        n_paths_w = int(np.unique(pids[mask_w]).size) if np.any(mask_w) else 0
        sl = _evaluate_barrier_slice(
            x_arr[mask_w],
            fate_arr[mask_w],
            fate_bin[mask_w] if fate_bin is not None else None,
            mask_w,
            n_paths_w,
            label=f"|coord - {center_f:g}| <= {w_val:g}",
            width=float(w_val),
            estimator=estimator,
            n_bins=n_bins_i,
            min_count=min_count_i,
            k=k_i,
            units=units,
            jitter=jit,
            seed=int(seed) + 1009 * (w_idx + 1),
        )
        slices_list.append(sl)
        if not sl.valid and sl.reason is not None:
            warn_list.append(f"width={w_val:g}: {sl.reason}")
            continue

        delta_mi_u[w_idx] = sl.mi_unsigned - uncond.mi_unsigned
        delta_mi_s[w_idx] = sl.mi_signed - uncond.mi_signed
        delta_r[w_idx] = sl.pearson_r - uncond.pearson_r
        delta_slope[w_idx] = sl.ols_slope - uncond.ols_slope

        both_r = np.isfinite(sl.pearson_r) & np.isfinite(uncond.pearson_r)
        sign_flips[w_idx] = both_r & (
            (sl.pearson_r * uncond.pearson_r) < 0.0
        )

        with np.errstate(divide="ignore", invalid="ignore"):
            sd_ratio[w_idx] = np.where(
                np.isfinite(uncond.group_sd) & (uncond.group_sd > 0.0),
                sl.group_sd / uncond.group_sd,
                np.nan,
            )

        sl_corr = _corr_from_cov(sl.slice_covariance)
        diff_corr = np.abs(sl_corr - uncond_corr)
        if n_groups > 1:
            off_mask = ~np.eye(n_groups, dtype=np.bool_)
            for g in range(n_groups):
                row_vals = diff_corr[g, off_mask[g]]
                if np.any(np.isfinite(row_vals)):
                    offdiag_corr_shift[w_idx, g] = float(np.nanmean(row_vals))
            if np.any(np.isfinite(diff_corr[off_mask])):
                cov_distortion[w_idx] = float(
                    np.sqrt(np.nansum(diff_corr[off_mask] ** 2))
                )
        else:
            offdiag_corr_shift[w_idx, 0] = 0.0
            cov_distortion[w_idx] = 0.0

    # Separate estimated-committor q_select bands (strictly separated provenance).
    q_slices_list: list[BarrierSliceMetrics] = []
    q_prov: DiagnosticProvenance | None = None
    if q_arr is not None and q_widths_arr is not None:
        q_dev = np.abs(q_arr - float(q_center))
        for q_idx, qw in enumerate(q_widths_arr.tolist()):
            mask_q = q_dev <= qw
            n_paths_q = int(np.unique(pids[mask_q]).size) if np.any(mask_q) else 0
            q_sl = _evaluate_barrier_slice(
                x_arr[mask_q],
                fate_arr[mask_q],
                fate_bin[mask_q] if fate_bin is not None else None,
                mask_q,
                n_paths_q,
                label=f"|q_select - {float(q_center):g}| <= {qw:g}",
                width=float(qw),
                estimator=estimator,
                n_bins=n_bins_i,
                min_count=min_count_i,
                k=k_i,
                units=units,
                jitter=jit,
                seed=int(seed) + 5003 * (q_idx + 1),
            )
            q_slices_list.append(q_sl)
            if not q_sl.valid and q_sl.reason is not None:
                warn_list.append(f"q_width={qw:g}: {q_sl.reason}")
        q_prov = DiagnosticProvenance(
            readout=fate_name,
            horizon=horizon,
            units=units,
            estimator=estimator,
            fate_name=fate_name,
            selector_name="estimated_q_band",
            action_spec=action_spec,
            candidate_varying_target=False,
        )

    # Trajectory-level block bootstrap (resample whole path_ids with replacement).
    boot_uncond_ranks = np.full((n_boot_i, n_groups), np.nan, dtype=np.float64)
    boot_slice_ranks = np.full(
        (n_widths, n_boot_i, n_groups), np.nan, dtype=np.float64
    )
    boot_uncond_mi = np.full((n_boot_i, n_groups), np.nan, dtype=np.float64)
    boot_slice_mi = np.full((n_widths, n_boot_i, n_groups), np.nan, dtype=np.float64)
    boot_slice_r = np.full((n_widths, n_boot_i, n_groups), np.nan, dtype=np.float64)

    if n_boot_i > 0 and unique_pids.size > 0:
        # Pre-index rows per unique trajectory for fast whole-path resampling.
        order = np.argsort(pids, kind="mergesort")
        sorted_pids = pids[order]
        boundaries = np.flatnonzero(np.diff(sorted_pids)) + 1
        path_row_groups = np.split(order, boundaries)
        n_unique_paths = len(path_row_groups)
        rng = np.random.default_rng(seed)

        uncond_supported = uncond.valid & np.isfinite(uncond.mi_unsigned)
        slice_supported = np.array(
            [sl.valid & np.isfinite(sl.mi_unsigned) for sl in slices_list],
            dtype=np.bool_,
        )

        for b in range(n_boot_i):
            drawn = rng.integers(0, n_unique_paths, size=n_unique_paths)
            b_rows = np.concatenate([path_row_groups[int(p)] for p in drawn])
            x_b = x_arr[b_rows]
            f_b = fate_arr[b_rows]
            fb_b = fate_bin[b_rows] if fate_bin is not None else None
            dev_b = abs_dev[b_rows]

            mi_u_b, _ = _quick_slice_mi_and_r(
                x_b,
                f_b,
                fb_b,
                estimator=estimator,
                n_bins=n_bins_i,
                min_count=min_count_i,
                k=k_i,
                units=units,
                jitter=jit,
                seed=int(seed) + 7919 + 31 * b,
            )
            # Mask groups unsupported at the point estimate before ranking.
            mi_u_masked = np.where(uncond_supported, mi_u_b, np.nan)
            boot_uncond_mi[b] = mi_u_b
            if np.any(np.isfinite(mi_u_masked)):
                boot_uncond_ranks[b] = _rank_desc(mi_u_masked)

            for w_idx, w_val in enumerate(widths_arr.tolist()):
                mw = dev_b <= w_val
                mi_w_b, r_w_b = _quick_slice_mi_and_r(
                    x_b[mw],
                    f_b[mw],
                    fb_b[mw] if fb_b is not None else None,
                    estimator=estimator,
                    n_bins=n_bins_i,
                    min_count=min_count_i,
                    k=k_i,
                    units=units,
                    jitter=jit,
                    seed=int(seed) + 104729 + 97 * b + 13 * w_idx,
                )
                boot_slice_mi[w_idx, b] = mi_w_b
                boot_slice_r[w_idx, b] = r_w_b
                mi_w_masked = np.where(slice_supported[w_idx], mi_w_b, np.nan)
                if np.any(np.isfinite(mi_w_masked)):
                    boot_slice_ranks[w_idx, b] = _rank_desc(mi_w_masked)

    boot_uncond_n_valid = np.sum(np.isfinite(boot_uncond_mi), axis=0).astype(np.int64)
    boot_slice_n_valid = np.sum(np.isfinite(boot_slice_mi), axis=1).astype(np.int64)
    boot_rank_shift_n_valid = np.zeros((n_widths, n_groups), dtype=np.int64)

    def _safe_ci_supported(
        samples_2d: NDArray[np.float64],
        supported_mask: NDArray[np.bool_],
    ) -> NDArray[np.float64]:
        """Compute 95% quantile CI only for point-supported groups with >= 2 valid draws."""
        out = np.full((2, samples_2d.shape[1]), np.nan, dtype=np.float64)
        if samples_2d.shape[0] < 2:
            return out
        for g in range(samples_2d.shape[1]):
            if not supported_mask[g]:
                continue
            col = samples_2d[:, g]
            fin = col[np.isfinite(col)]
            if fin.size >= 2:
                out[:, g] = np.quantile(fin, [0.025, 0.975])
        return out

    uncond_supp_mask = uncond.valid & np.isfinite(uncond.mi_unsigned)
    boot_uncond_mi_ci = _safe_ci_supported(boot_uncond_mi, uncond_supp_mask)
    boot_slice_mi_ci = np.full((n_widths, 2, n_groups), np.nan, dtype=np.float64)
    boot_slice_r_ci = np.full((n_widths, 2, n_groups), np.nan, dtype=np.float64)
    boot_rank_mean = np.full((n_widths, n_groups), np.nan, dtype=np.float64)
    boot_rank_std = np.full((n_widths, n_groups), np.nan, dtype=np.float64)
    boot_rank_ci = np.full((n_widths, 2, n_groups), np.nan, dtype=np.float64)
    boot_rank_shift_mean = np.full((n_widths, n_groups), np.nan, dtype=np.float64)
    boot_rank_shift_se = np.full((n_widths, n_groups), np.nan, dtype=np.float64)

    for w_idx, sl in enumerate(slices_list):
        sl_mi_supp = sl.valid & np.isfinite(sl.mi_unsigned)
        sl_r_supp = sl.valid & np.isfinite(sl.pearson_r)
        boot_slice_mi_ci[w_idx] = _safe_ci_supported(boot_slice_mi[w_idx], sl_mi_supp)
        boot_slice_r_ci[w_idx] = _safe_ci_supported(boot_slice_r[w_idx], sl_r_supp)
        boot_rank_ci[w_idx] = _safe_ci_supported(boot_slice_ranks[w_idx], sl_mi_supp)
        rank_shifts = boot_uncond_ranks - boot_slice_ranks[w_idx]
        for g in range(n_groups):
            if sl_mi_supp[g]:
                rk_fin = boot_slice_ranks[w_idx, :, g]
                rk_fin = rk_fin[np.isfinite(rk_fin)]
                if rk_fin.size >= 2:
                    boot_rank_mean[w_idx, g] = float(np.mean(rk_fin))
                    boot_rank_std[w_idx, g] = float(np.std(rk_fin, ddof=1))
            if sl_mi_supp[g] and uncond_supp_mask[g]:
                sh_fin = rank_shifts[:, g]
                sh_fin = sh_fin[np.isfinite(sh_fin)]
                boot_rank_shift_n_valid[w_idx, g] = int(sh_fin.size)
                if sh_fin.size >= 2:
                    boot_rank_shift_mean[w_idx, g] = float(np.mean(sh_fin))
                    boot_rank_shift_se[w_idx, g] = float(np.std(sh_fin, ddof=1))

    provenance = DiagnosticProvenance(
        readout=fate_name,
        horizon=horizon,
        units=units,
        estimator=estimator,
        fate_name=fate_name,
        selector_name=selector_name,
        action_spec=action_spec,
        candidate_varying_target=False,
    )

    return BarrierDiagnosticResult(
        group_names=names,
        center=center_f,
        widths=widths_arr,
        weights=weights_arr,
        estimator=estimator,
        units=units,
        min_count=min_count_i,
        n_boot=n_boot_i,
        unconditional=uncond,
        slices=tuple(slices_list),
        q_slices=tuple(q_slices_list),
        q_provenance=q_prov,
        delta_mi_unsigned=delta_mi_u,
        delta_mi_signed=delta_mi_s,
        delta_pearson_r=delta_r,
        delta_ols_slope=delta_slope,
        sign_flips=sign_flips,
        sd_ratio=sd_ratio,
        offdiag_corr_shift=offdiag_corr_shift,
        covariance_distortion=cov_distortion,
        boot_uncond_ranks=boot_uncond_ranks,
        boot_slice_ranks=boot_slice_ranks,
        boot_uncond_n_valid=boot_uncond_n_valid,
        boot_slice_n_valid=boot_slice_n_valid,
        boot_rank_shift_n_valid=boot_rank_shift_n_valid,
        boot_uncond_mi_ci=boot_uncond_mi_ci,
        boot_slice_mi_ci=boot_slice_mi_ci,
        boot_slice_r_ci=boot_slice_r_ci,
        boot_rank_mean=boot_rank_mean,
        boot_rank_std=boot_rank_std,
        boot_rank_ci=boot_rank_ci,
        boot_rank_shift_mean=boot_rank_shift_mean,
        boot_rank_shift_se=boot_rank_shift_se,
        path_ids=unique_pids,
        warnings=tuple(dict.fromkeys(warn_list)),
        provenance=provenance,
    )


def screen_and_rank(
    scores: (
        BarrierDiagnosticResult
        | MesoscaleDriversResult
        | Mapping[str, Any]
        | NDArray[np.floating]
    ),
    *,
    null_scores: NDArray[np.floating] | None = None,
    path_id: Sequence[int] | NDArray[np.integer] | None = None,
    alpha: float = 0.05,
    top_k: int = 2,
    seed: int = 0,
    width_index: int = -1,
    low_variance_ratio: float = 0.65,
    rank_shift_z_threshold: float = 1.5,
    zero_marginal_rel_tol: float = 0.05,
) -> ScreenAndRankResult:
    """Screen candidates and prioritize paired perturbations without silent drops.

    Combines unconditional versus barrier-selected rankings, bootstrap-standardized
    rank shifts, calibrated permutation null flags, collider-decoy warnings, and
    low-variance / zero-marginal preservation so downstream intervention testing
    sees every disputed or hidden-interaction candidate.

    Inferential ranks (``unconditional_ranks``, ``selected_ranks``,
    ``signed_selected_ranks``) remain ``NaN`` for unsupported groups and are kept
    separate from the exploration-backed ``perturbation_priority`` ordering.
    Top-1 winner swaps are flagged as rank-flip disputes independently of
    ``top_k`` membership.

    Parameters
    ----------
    scores : BarrierDiagnosticResult, MesoscaleDriversResult, Mapping, or 1D array
        Score object produced by :func:`barrier_diagnostic`,
        :func:`mesoscale_drivers`, a dictionary with ``"unconditional"`` (and
        optional 1D ``"selected"``, ``"signed_selected"``, ``"pearson_r_selected"``,
        ``"group_sd"``, ``"offdiag_corr_shift"``, ``"sign_flips"``), or a 1D
        score vector.
    null_scores : NDArray[np.floating] or None, default=None
        Optional 2D array of shape ``(n_perm, n_groups)`` from a null or
        permutation distribution for calibrated one-sided p-values
        ``(1 + count(finite_null >= obs)) / (n_valid + 1)``. Nonfinite null
        entries are excluded rather than counted as non-exceedances, and
        max-statistic p-values use only complete finite rows.
    path_id : Sequence[int] or NDArray[np.integer] or None, default=None
        Optional trajectory identifiers validated against ``scores`` when both
        are provided.
    alpha : float, default=0.05
        Significance threshold in ``(0, 1)`` for calibrated association flags.
    top_k : int, default=2
        Number of top-ranked candidates highlighted for consensus and dispute
        checks. Top-1 winner swaps are always flagged as disputes regardless of
        ``top_k``.
    seed : int, default=0
        Random seed reserved for reproducible downstream extensions.
    width_index : int, default=-1
        Which barrier slice index to use when ``scores`` is a
        :class:`BarrierDiagnosticResult` (defaults to the last width).
    low_variance_ratio : float, default=0.65
        Flag a group with ``low_variance_warning`` when its SD is at or below
        ``low_variance_ratio * median(group_sd)``.
    rank_shift_z_threshold : float, default=1.5
        Bootstrap-standardized rank shift threshold for flagging a dispute.
    zero_marginal_rel_tol : float, default=0.05
        Relative threshold below which a candidate's marginal score is flagged as
        ``zero_marginal_candidate`` (still explicitly retained for perturbation).

    Returns
    -------
    result : ScreenAndRankResult
        Rankings, calibrated null flags, dispute/warning masks, and perturbation
        priorities over all ``n_groups`` candidates.
    """
    alpha_f = float(alpha)
    if not (0.0 < alpha_f < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}")
    top_k_i = _validate_positive_int(top_k, "top_k")
    _ = int(seed)

    warn_list: list[str] = []
    provenance: DiagnosticProvenance | None = None
    group_sd: NDArray[np.float64] | None = None
    offdiag_shift: NDArray[np.float64] | None = None
    explicit_sign_flips: NDArray[np.bool_] | None = None
    pearson_r_sel: NDArray[np.float64] | None = None
    boot_shift_mean: NDArray[np.float64] | None = None
    boot_shift_se: NDArray[np.float64] | None = None
    boot_shift_n_valid: NDArray[np.int64] | None = None
    boot_rank_sd: NDArray[np.float64] | None = None
    has_selected_scores = False

    if isinstance(scores, BarrierDiagnosticResult):
        provenance = scores.provenance
        names = scores.group_names
        n_groups = len(names)
        has_selected_scores = True
        if not scores.slices:
            raise ValueError("BarrierDiagnosticResult contains no barrier slices")
        try:
            sl = scores.slices[width_index]
            w_idx = width_index if width_index >= 0 else len(scores.slices) + width_index
        except IndexError as exc:
            raise IndexError(
                f"width_index={width_index} out of bounds for {len(scores.slices)} slices"
            ) from exc

        uncond_scores = scores.unconditional.mi_unsigned.copy()
        sel_scores = sl.mi_unsigned.copy()
        signed_sel = sl.mi_signed.copy()
        pearson_r_sel = sl.pearson_r.copy()
        group_sd = (
            sl.group_sd.copy()
            if np.any(np.isfinite(sl.group_sd))
            else scores.unconditional.group_sd.copy()
        )
        offdiag_shift = scores.offdiag_corr_shift[w_idx].copy()
        explicit_sign_flips = scores.sign_flips[w_idx].copy()
        boot_shift_mean = scores.boot_rank_shift_mean[w_idx].copy()
        boot_shift_se = scores.boot_rank_shift_se[w_idx].copy()
        boot_shift_n_valid = scores.boot_rank_shift_n_valid[w_idx].copy()
        boot_rank_sd = scores.boot_rank_std[w_idx].copy()
        if not sl.valid:
            warn_list.append(
                f"selected barrier slice is invalid ({sl.reason}); retaining all candidates as uncertain"
            )
        if path_id is not None:
            pids_in = np.unique(_integer_labels(path_id))
            if not np.array_equal(pids_in, scores.path_ids):
                warn_list.append(
                    "supplied path_id set differs from BarrierDiagnosticResult.path_ids"
                )
    elif isinstance(scores, MesoscaleDriversResult):
        provenance = scores.provenance
        names = scores.group_names
        n_groups = len(names)
        has_selected_scores = True
        uncond_scores = scores.area_external.copy()
        sel_scores = scores.area_conditional.copy()
        signed_sel = sel_scores.copy()
        if scores.candidate_varying_target:
            warn_list.append(
                "scores come from candidate_varying_target=True; rankings do not reflect a fixed set function"
            )
        if np.any(scores.constant_groups):
            warn_list.append("constant/zero-variance groups present in scores")
    elif isinstance(scores, Mapping):
        if "unconditional" not in scores:
            raise ValueError("Mapping scores must contain key 'unconditional'")
        uncond_scores = np.asarray(
            _real_array(scores["unconditional"], "unconditional"), dtype=np.float64
        )
        if uncond_scores.ndim != 1 or uncond_scores.size == 0:
            raise ValueError("scores['unconditional'] must be a non-empty 1D array")
        n_groups = int(uncond_scores.shape[0])
        names = _default_group_names(n_groups, scores.get("group_names"))
        if "selected" in scores and scores["selected"] is not None:
            sel_scores = _validate_aux_1d(scores["selected"], n_groups, "selected")
            has_selected_scores = True
        else:
            sel_scores = uncond_scores.copy()
        if "signed_selected" in scores and scores["signed_selected"] is not None:
            signed_sel = _validate_aux_1d(
                scores["signed_selected"], n_groups, "signed_selected"
            )
        else:
            signed_sel = sel_scores.copy()
        if "pearson_r_selected" in scores and scores["pearson_r_selected"] is not None:
            pearson_r_sel = _validate_aux_1d(
                scores["pearson_r_selected"], n_groups, "pearson_r_selected"
            )
        if "group_sd" in scores and scores["group_sd"] is not None:
            group_sd = _validate_aux_1d(scores["group_sd"], n_groups, "group_sd")
        if "offdiag_corr_shift" in scores and scores["offdiag_corr_shift"] is not None:
            offdiag_shift = _validate_aux_1d(
                scores["offdiag_corr_shift"], n_groups, "offdiag_corr_shift"
            )
        if "sign_flips" in scores and scores["sign_flips"] is not None:
            explicit_sign_flips = _validate_aux_1d(
                scores["sign_flips"], n_groups, "sign_flips", is_bool=True
            )
        if "provenance" in scores and isinstance(
            scores["provenance"], DiagnosticProvenance
        ):
            provenance = scores["provenance"]
    else:
        uncond_scores = np.asarray(_real_array(scores, "scores"), dtype=np.float64)
        if uncond_scores.ndim != 1 or uncond_scores.size == 0:
            raise ValueError("Array scores must be a non-empty 1D array")
        n_groups = int(uncond_scores.shape[0])
        names = _default_group_names(n_groups, None)
        sel_scores = uncond_scores.copy()
        signed_sel = uncond_scores.copy()

    if sel_scores.shape != (n_groups,) or signed_sel.shape != (n_groups,):
        raise ValueError("All score vectors must share shape (n_groups,)")

    top_k_eff = min(top_k_i, n_groups)

    # Inferential ranks stay strictly NaN for unsupported/nonfinite entries.
    uncond_ranks = _rank_desc(uncond_scores)
    sel_ranks = _rank_desc(sel_scores)
    signed_sel_ranks = _rank_desc(signed_sel)
    rank_shift = uncond_ranks - sel_ranks

    rank_shift_z = np.full(n_groups, np.nan, dtype=np.float64)
    if boot_shift_mean is not None and boot_shift_se is not None:
        for g in range(n_groups):
            has_draws = (
                boot_shift_n_valid is None or int(boot_shift_n_valid[g]) >= 2
            )
            if (
                has_draws
                and np.isfinite(boot_shift_mean[g])
                and np.isfinite(boot_shift_se[g])
            ):
                if boot_shift_se[g] > 1e-12:
                    rank_shift_z[g] = boot_shift_mean[g] / boot_shift_se[g]
                elif abs(boot_shift_mean[g]) > 0.0:
                    rank_shift_z[g] = float(np.sign(boot_shift_mean[g])) * float("inf")
                else:
                    rank_shift_z[g] = 0.0

    rank_instability = (
        boot_rank_sd.copy()
        if boot_rank_sd is not None and np.any(np.isfinite(boot_rank_sd))
        else np.abs(rank_shift)
    )

    invalid_support = (~np.isfinite(uncond_scores)) | (~np.isfinite(sel_scores))

    # Calibrated permutation/null p-values:
    # - NEVER substitute unconditional scores when selected scores are missing.
    # - Exclude nonfinite null entries rather than counting them as non-exceedances.
    # - Max-statistic p-values use only complete finite rows.
    p_values: NDArray[np.float64] | None = None
    p_values_max_stat: NDArray[np.float64] | None = None
    n_null_valid: NDArray[np.int64] | None = None
    n_null_complete_rows: int | None = None
    associated_flags: NDArray[np.bool_] | None = None
    if null_scores is not None:
        null_arr = np.asarray(_real_array(null_scores, "null_scores"), dtype=np.float64)
        if null_arr.ndim != 2 or null_arr.shape[1] != n_groups or null_arr.shape[0] == 0:
            raise ValueError(
                f"null_scores must have shape (n_perm, {n_groups}) with n_perm >= 1, "
                f"got {null_arr.shape}"
            )
        finite_null = np.isfinite(null_arr)
        n_null_valid = np.sum(finite_null, axis=0).astype(np.int64)
        complete_rows = np.all(finite_null, axis=1)
        n_null_complete_rows = int(np.sum(complete_rows))
        if not bool(np.all(finite_null)):
            warn_list.append(
                f"nonfinite_null_scores_filtered: {n_null_complete_rows}/{null_arr.shape[0]} complete finite null rows"
            )

        obs_for_null = sel_scores if has_selected_scores else uncond_scores
        p_values = np.full(n_groups, np.nan, dtype=np.float64)
        p_values_max_stat = np.full(n_groups, np.nan, dtype=np.float64)
        complete_row_max = (
            np.max(null_arr[complete_rows], axis=1)
            if n_null_complete_rows > 0
            else np.empty(0, dtype=np.float64)
        )
        for g in range(n_groups):
            if not np.isfinite(obs_for_null[g]):
                continue
            m_g = int(n_null_valid[g])
            if m_g > 0:
                valid_col = null_arr[finite_null[:, g], g]
                hits = int(np.sum(valid_col >= obs_for_null[g]))
                p_values[g] = (1.0 + hits) / float(m_g + 1)
            if n_null_complete_rows > 0:
                hits_max = int(np.sum(complete_row_max >= obs_for_null[g]))
                p_values_max_stat[g] = (1.0 + hits_max) / float(
                    n_null_complete_rows + 1
                )
        associated_flags = np.isfinite(p_values) & (p_values <= alpha_f)

    # Explicit dispute, collider-decoy, low-variance, and zero-marginal flags.
    # Use Pearson r direction when available so raw negative KSG noise on a
    # positively correlated variable cannot trigger false directional warnings.
    if pearson_r_sel is not None:
        has_positive_dir = bool(
            np.any(np.isfinite(pearson_r_sel) & (pearson_r_sel > 0.0))
        )
        neg_dir = np.isfinite(pearson_r_sel) & (pearson_r_sel < 0.0)
    else:
        has_positive_dir = bool(
            np.any(np.isfinite(signed_sel) & (signed_sel > 0.0))
        )
        neg_dir = (
            np.isfinite(signed_sel)
            & np.isfinite(sel_scores)
            & (sel_scores > 0.0)
            & (signed_sel < 0.0)
        )

    sel_top_k = np.isfinite(sel_ranks) & (sel_ranks <= max(top_k_eff, 1))
    uncond_top_k = np.isfinite(uncond_ranks) & (uncond_ranks <= max(top_k_eff, 1))
    signed_top_k = np.isfinite(signed_sel_ranks) & (
        signed_sel_ranks <= max(top_k_eff, 1)
    )
    both_ranks_fin = np.isfinite(uncond_ranks) & np.isfinite(sel_ranks)

    neg_signed_top = (
        neg_dir
        & has_positive_dir
        & (
            sel_top_k
            | (
                np.isfinite(sel_ranks)
                & np.isfinite(signed_sel_ranks)
                & (np.abs(sel_ranks - signed_sel_ranks) >= 2.0)
            )
        )
    )
    # Flag top-1 winner swaps independently of top_k set membership.
    top1_winner_swap = both_ranks_fin & (
        (uncond_ranks == 1.0) != (sel_ranks == 1.0)
    )
    large_shift = both_ranks_fin & (np.abs(rank_shift) >= 1.0) & (
        (np.isfinite(rank_shift_z) & (np.abs(rank_shift_z) >= rank_shift_z_threshold))
        | np.isinf(rank_shift_z)
        | (uncond_top_k != sel_top_k)
        | top1_winner_swap
    )
    sign_flip_mask = (
        explicit_sign_flips
        if explicit_sign_flips is not None
        else np.zeros(n_groups, dtype=np.bool_)
    )
    rank_flip_dispute = (
        neg_signed_top
        | large_shift
        | top1_winner_swap
        | (sign_flip_mask & (sel_top_k | uncond_top_k))
    )

    if offdiag_shift is not None and np.any(np.isfinite(offdiag_shift)):
        med_shift = float(np.nanmedian(offdiag_shift))
        elevated_cov_shift = np.isfinite(offdiag_shift) & (
            offdiag_shift > max(0.05, 1.25 * med_shift)
        )
    else:
        elevated_cov_shift = np.zeros(n_groups, dtype=np.bool_)
    collider_decoy_warning = (
        neg_signed_top
        & (
            elevated_cov_shift
            | sign_flip_mask
            | (np.isfinite(rank_shift) & (rank_shift > 0.0))
        )
    ) | (sign_flip_mask & elevated_cov_shift & sel_top_k)

    low_variance_warning = np.zeros(n_groups, dtype=np.bool_)
    inv_var_boost = np.zeros(n_groups, dtype=np.float64)
    if group_sd is not None and np.any(np.isfinite(group_sd) & (group_sd > 0.0)):
        pos_sd = group_sd[np.isfinite(group_sd) & (group_sd > 0.0)]
        med_sd = float(np.median(pos_sd))
        if med_sd > 0.0:
            low_variance_warning = (
                np.isfinite(group_sd)
                & (group_sd > 0.0)
                & (group_sd <= float(low_variance_ratio) * med_sd)
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(
                    np.isfinite(group_sd) & (group_sd > 0.0),
                    med_sd / group_sd,
                    2.0,
                )
            inv_var_boost = np.clip(ratio - 1.0, 0.0, 2.0)

    # Flag near-zero / unassociated marginal candidates without dropping them.
    ref_scores = np.where(np.isfinite(uncond_scores), uncond_scores, sel_scores)
    max_abs = (
        float(np.nanmax(np.abs(ref_scores)))
        if np.any(np.isfinite(ref_scores))
        else 0.0
    )
    zero_thresh = max(1e-6, float(zero_marginal_rel_tol) * max_abs)
    zero_marginal_candidate = np.isfinite(ref_scores) & (ref_scores <= zero_thresh)
    if associated_flags is not None:
        zero_marginal_candidate = zero_marginal_candidate | (
            (~invalid_support) & (~associated_flags)
        )

    high_rank_instab = np.isfinite(rank_instability) & (rank_instability >= 1.0)

    uncertain_mask = (
        rank_flip_dispute
        | collider_decoy_warning
        | low_variance_warning
        | zero_marginal_candidate
        | invalid_support
        | high_rank_instab
    )
    uncertain_candidates = tuple(int(g) for g in np.flatnonzero(uncertain_mask))
    retained_candidates = tuple(range(n_groups))

    # Exploration-backed perturbation priority (cleanly separated from inferential NaN ranks).
    top_bonus = np.where(uncond_top_k | sel_top_k | signed_top_k, 1.0, 0.0)
    dispute_bonus = (
        2.0 * collider_decoy_warning.astype(np.float64)
        + 1.5 * rank_flip_dispute.astype(np.float64)
        + 0.75 * low_variance_warning.astype(np.float64)
        + 0.25 * inv_var_boost
        + 0.25
        * np.where(
            np.isfinite(rank_instability), np.minimum(rank_instability, 3.0), 0.5
        )
        + 0.25 * invalid_support.astype(np.float64)
    )
    fallback_rank = float(n_groups + 1)
    best_expl_rank = np.minimum(
        np.where(np.isfinite(uncond_ranks), uncond_ranks, fallback_rank),
        np.where(np.isfinite(sel_ranks), sel_ranks, fallback_rank),
    )
    norm_rank_term = (fallback_rank - best_expl_rank) / float(max(n_groups, 1))
    # Exploration floor guarantees zero-marginal (e.g. XOR) sources remain positive-priority.
    exploration_floor = 0.15 + 0.10 * zero_marginal_candidate.astype(np.float64)
    perturbation_priority = (
        exploration_floor + top_bonus + dispute_bonus + 0.5 * norm_rank_term
    )
    perturbation_order = np.argsort(-perturbation_priority, kind="mergesort").astype(
        np.int64
    )

    status_list: list[str] = []
    for g in range(n_groups):
        if invalid_support[g]:
            status_list.append("invalid_support")
        elif collider_decoy_warning[g]:
            status_list.append("disputed_collider_decoy")
        elif rank_flip_dispute[g]:
            status_list.append("disputed_rank_flip")
        elif low_variance_warning[g]:
            status_list.append("low_variance_candidate")
        elif bool(uncond_top_k[g]) and bool(signed_top_k[g]):
            status_list.append("consensus_top")
        elif zero_marginal_candidate[g]:
            status_list.append("zero_marginal_retain")
        else:
            status_list.append("standard")

    return ScreenAndRankResult(
        group_names=names,
        unconditional_scores=uncond_scores,
        selected_scores=sel_scores,
        signed_selected_scores=signed_sel,
        unconditional_ranks=uncond_ranks,
        selected_ranks=sel_ranks,
        signed_selected_ranks=signed_sel_ranks,
        rank_shift=rank_shift,
        rank_shift_z=rank_shift_z,
        rank_instability=rank_instability,
        p_values=p_values,
        p_values_max_stat=p_values_max_stat,
        n_null_valid=n_null_valid,
        n_null_complete_rows=n_null_complete_rows,
        associated_flags=associated_flags,
        rank_flip_dispute=rank_flip_dispute,
        collider_decoy_warning=collider_decoy_warning,
        low_variance_warning=low_variance_warning,
        zero_marginal_candidate=zero_marginal_candidate,
        uncertain_candidates=uncertain_candidates,
        retained_candidates=retained_candidates,
        perturbation_priority=perturbation_priority,
        perturbation_order=perturbation_order,
        candidate_status=tuple(status_list),
        top_k=top_k_eff,
        alpha=alpha_f,
        warnings=tuple(dict.fromkeys(warn_list)),
        provenance=provenance,
    )


__all__ = [
    "BarrierDiagnosticResult",
    "BarrierSliceMetrics",
    "DiagnosticProvenance",
    "MesoscaleDriversResult",
    "ScreenAndRankResult",
    "barrier_diagnostic",
    "mesoscale_drivers",
    "screen_and_rank",
]
