"""Spectral information rates and lagged information impact for Gaussian time series in nats.

Welch densities are per Hz. Rates use the spectrum multiplied by ``fs`` and the
mean over all distinct Fourier bins, so results are in nats per sample. For
rates, choose ``nperseg`` small enough to give at least as many segments as
channels. A singular estimated spectral matrix raises ``ValueError``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from .. import _core
from ..utils.utils import _integer_lags
from .utils import _f64_2d


def construct_csd_tensor(
    idxs: tuple[int, ...], data: NDArray[np.floating], fs: float = 1, nperseg: int = 1024
) -> tuple[NDArray[np.complexfloating], NDArray[np.floating]]:
    """Estimate the two-sided Welch cross-spectral density tensor for ``(d, n_samples)`` time series.

    Parameters
    ----------
    idxs : tuple[int, ...]
        Channel indices of length ``k`` to include in the tensor.
    data : NDArray[np.floating]
        Multivariate time series of shape ``(d, n_samples)``.
    fs : float, optional
        Sampling frequency in Hz. Default is ``1``.
    nperseg : int, optional
        Segment length for Welch estimation with a periodic Hann window and
        50 percent overlap. Clamped to ``n_samples``. Default is ``1024``.

    Returns
    -------
    csd : NDArray[np.complexfloating]
        FFT-shifted Hermitian cross-spectral density tensor of shape
        ``(m, k, k)``, where ``m = min(nperseg, n_samples)`` and
        ``k = len(idxs)``.
    omega : NDArray[np.floating]
        FFT-shifted angular frequencies of shape ``(m,)`` in radians per
        sample spanning ``[-pi, pi)``.
    """
    return _core.gaussian.construct_csd_tensor(
        list(idxs), _f64_2d(data), float(fs), int(nperseg)
    )


def differential_entropy_rate(
    idxs: tuple[int, ...],
    data: NDArray[np.floating],
    fs: float = 1,
    nperseg: int = 1024,
) -> tuple[NDArray[np.floating], float]:
    """Compute spectral and integrated Gaussian differential entropy rate in nats per sample for ``(d, n_samples)`` data.

    Parameters
    ----------
    idxs : tuple[int, ...]
        Channel indices to include.
    data : NDArray[np.floating]
        Multivariate time series of shape ``(d, n_samples)``.
    fs : float, optional
        Sampling frequency in Hz. Default is ``1``.
    nperseg : int, optional
        Segment length for Welch cross-spectral density estimation. Default
        is ``1024``.

    Returns
    -------
    ptw : NDArray[np.floating]
        Spectral differential entropy rate of shape ``(m,)`` in nats per
        sample across FFT-shifted frequency bins, where
        ``m = min(nperseg, n_samples)``.
    avg : float
        Integrated differential entropy rate in nats per sample.
    """
    return _core.gaussian.differential_entropy_rate(
        list(idxs), _f64_2d(data), float(fs), int(nperseg)
    )


def mutual_information_rate(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    data: NDArray[np.floating],
    fs: float = 1,
    nperseg: int = 1024,
) -> tuple[NDArray[np.floating], float]:
    """Compute spectral and integrated Gaussian mutual information rate in nats per sample for ``(d, n_samples)`` data.

    Parameters
    ----------
    idxs_x : tuple[int, ...]
        Channel indices for the first variable set ``X``.
    idxs_y : tuple[int, ...]
        Channel indices for the second variable set ``Y``.
    data : NDArray[np.floating]
        Multivariate time series of shape ``(d, n_samples)``.
    fs : float, optional
        Sampling frequency in Hz. Default is ``1``.
    nperseg : int, optional
        Segment length for Welch cross-spectral density estimation. Default
        is ``1024``.

    Returns
    -------
    ptw : NDArray[np.floating]
        Spectral mutual information rate of shape ``(m,)`` in nats per sample
        across FFT-shifted frequency bins, where
        ``m = min(nperseg, n_samples)``.
    avg : float
        Integrated mutual information rate between ``X`` and ``Y`` in nats
        per sample.
    """
    return _core.gaussian.mutual_information_rate(
        list(idxs_x), list(idxs_y), _f64_2d(data), float(fs), int(nperseg)
    )


def total_correlation_rate(
    idxs: tuple[int, ...],
    data: NDArray[np.floating],
    fs: float = 1,
    nperseg: int = 1024,
) -> tuple[NDArray[np.floating], float]:
    """Compute spectral and integrated Gaussian total correlation rate in nats per sample for ``(d, n_samples)`` data.

    Parameters
    ----------
    idxs : tuple[int, ...]
        Channel indices to include.
    data : NDArray[np.floating]
        Multivariate time series of shape ``(d, n_samples)``.
    fs : float, optional
        Sampling frequency in Hz. Default is ``1``.
    nperseg : int, optional
        Segment length for Welch cross-spectral density estimation. Default
        is ``1024``.

    Returns
    -------
    ptw : NDArray[np.floating]
        Spectral total correlation rate of shape ``(m,)`` in nats per sample
        across FFT-shifted frequency bins, where
        ``m = min(nperseg, n_samples)``.
    avg : float
        Integrated total correlation rate in nats per sample.
    """
    return _core.gaussian.total_correlation_rate(
        list(idxs), _f64_2d(data), float(fs), int(nperseg)
    )


def k_wms_rate(
    idxs: tuple[int, ...],
    k: int,
    data: NDArray[np.floating],
    fs: float = 1,
    nperseg: int = 1024,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    """Compute spectral and integrated ``k``-th order Gaussian whole-minus-sum rate in nats per sample for ``(d, n_samples)`` data.

    Parameters
    ----------
    idxs : tuple[int, ...]
        Channel indices to include.
    k : int
        Order parameter in ``(n - k) * TC_rate(X) - sum_i TC_rate(X_{-i})``.
        Setting ``k=0`` gives S-information rate, ``k=1`` gives dual total
        correlation rate, and ``k=2`` gives negative O-information rate.
    data : NDArray[np.floating]
        Multivariate time series of shape ``(d, n_samples)``.
    fs : float, optional
        Sampling frequency in Hz. Default is ``1``.
    nperseg : int, optional
        Segment length for Welch cross-spectral density estimation. Default
        is ``1024``.
    verbose : bool, optional
        Accepted for interface compatibility and unused. Default is ``False``.

    Returns
    -------
    ptw : NDArray[np.floating]
        Spectral ``k``-th order rate of shape ``(m,)`` in nats per sample
        across FFT-shifted frequency bins, where
        ``m = min(nperseg, n_samples)``.
    avg : float
        Integrated ``k``-th order rate in nats per sample.
    """
    return _core.gaussian.k_wms_rate(
        list(idxs), int(k), _f64_2d(data), float(fs), int(nperseg)
    )


def s_information_rate(
    idxs: tuple[int, ...],
    data: NDArray[np.floating],
    fs: float = 1,
    nperseg: int = 1024,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    """Compute spectral and integrated Gaussian S-information rate in nats per sample for ``(d, n_samples)`` data.

    Parameters
    ----------
    idxs : tuple[int, ...]
        Channel indices to include.
    data : NDArray[np.floating]
        Multivariate time series of shape ``(d, n_samples)``.
    fs : float, optional
        Sampling frequency in Hz. Default is ``1``.
    nperseg : int, optional
        Segment length for Welch cross-spectral density estimation. Default
        is ``1024``.
    verbose : bool, optional
        Accepted for interface compatibility and unused. Default is ``False``.

    Returns
    -------
    ptw : NDArray[np.floating]
        Spectral S-information rate of shape ``(m,)`` in nats per sample
        across FFT-shifted frequency bins, where
        ``m = min(nperseg, n_samples)``.
    avg : float
        Integrated S-information rate in nats per sample.
    """
    return _core.gaussian.s_information_rate(
        list(idxs), _f64_2d(data), float(fs), int(nperseg)
    )


def dual_total_correlation_rate(
    idxs: tuple[int, ...],
    data: NDArray[np.floating],
    fs: float = 1,
    nperseg: int = 1024,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    """Compute spectral and integrated Gaussian dual total correlation rate in nats per sample for ``(d, n_samples)`` data.

    Parameters
    ----------
    idxs : tuple[int, ...]
        Channel indices to include.
    data : NDArray[np.floating]
        Multivariate time series of shape ``(d, n_samples)``.
    fs : float, optional
        Sampling frequency in Hz. Default is ``1``.
    nperseg : int, optional
        Segment length for Welch cross-spectral density estimation. Default
        is ``1024``.
    verbose : bool, optional
        Accepted for interface compatibility and unused. Default is ``False``.

    Returns
    -------
    ptw : NDArray[np.floating]
        Spectral dual total correlation rate of shape ``(m,)`` in nats per
        sample across FFT-shifted frequency bins, where
        ``m = min(nperseg, n_samples)``.
    avg : float
        Integrated dual total correlation rate in nats per sample.
    """
    return _core.gaussian.dual_total_correlation_rate(
        list(idxs), _f64_2d(data), float(fs), int(nperseg)
    )


def o_information_rate(
    idxs: tuple[int, ...],
    data: NDArray[np.floating],
    fs: float = 1,
    nperseg: int = 1024,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    """Compute spectral and integrated Gaussian O-information rate in nats per sample for ``(d, n_samples)`` data.

    Parameters
    ----------
    idxs : tuple[int, ...]
        Channel indices to include.
    data : NDArray[np.floating]
        Multivariate time series of shape ``(d, n_samples)``.
    fs : float, optional
        Sampling frequency in Hz. Default is ``1``.
    nperseg : int, optional
        Segment length for Welch cross-spectral density estimation. Default
        is ``1024``.
    verbose : bool, optional
        Accepted for interface compatibility and unused. Default is ``False``.

    Returns
    -------
    ptw : NDArray[np.floating]
        Spectral O-information rate of shape ``(m,)`` in nats per sample
        across FFT-shifted frequency bins, where
        ``m = min(nperseg, n_samples)``.
    avg : float
        Integrated O-information rate in nats per sample.
    """
    return _core.gaussian.o_information_rate(
        list(idxs), _f64_2d(data), float(fs), int(nperseg)
    )


def fftfreqs_hz(nperseg: int, fs: int) -> NDArray[np.floating]:
    """Return FFT-shifted frequency bin centers in Hz for a segment of length ``nperseg``.

    Parameters
    ----------
    nperseg : int
        Number of FFT frequency bins.
    fs : float
        Sampling frequency in Hz.

    Returns
    -------
    NDArray[np.floating]
        1D array of FFT-shifted frequencies of shape ``(nperseg,)`` in Hz.
    """
    return _core.gaussian.fftfreqs_hz(int(nperseg), float(fs))


def information_decay(
    data: NDArray[np.floating],
    lags: list[int] | tuple[int, ...] | NDArray[np.integer] | None = None,
    target_idxs: tuple[int, ...] | None = None,
    source_idxs: tuple[int, ...] | None = None,
    mode: str = "node_to_system",
) -> NDArray[np.floating]:
    """Compute lagged Gaussian mutual information decay curves in nats for ``(d, n_samples)`` time series.

    Parameters
    ----------
    data : NDArray[np.floating]
        Multivariate time series of shape ``(d, n_samples)``.
    lags : list[int] or tuple[int, ...] or NDArray[np.integer] or None, optional
        Non-negative integer lag steps to evaluate. Uses ``1..20`` when
        ``None``. Lag ``0`` raises an error if any target index also appears
        in ``source_idxs``. Default is ``None``.
    target_idxs : tuple[int, ...] or None, optional
        Indices of target nodes to evaluate. Uses all ``d`` variables when
        ``None``. Default is ``None``.
    source_idxs : tuple[int, ...] or None, optional
        Indices of system variables paired with each target. Uses all ``d``
        variables when ``None``. Default is ``None``.
    mode : str, optional
        Direction of lagged mutual information. ``"node_to_system"`` (alias
        ``"source"``) evaluates ``I(X_i(t), X_sources(t + lag))``.
        ``"system_to_node"`` (alias ``"sink"``) evaluates
        ``I(X_i(t + lag), X_sources(t))``. Default is ``"node_to_system"``.

    Returns
    -------
    NDArray[np.floating]
        Lagged mutual information curves of shape ``(n_targets, n_lags)`` in
        nats.
    """
    lag_list = list(range(1, 21)) if lags is None else _integer_lags(lags)
    return _core.impact.gaussian_information_decay(
        _f64_2d(data),
        lag_list,
        list(target_idxs) if target_idxs is not None else None,
        list(source_idxs) if source_idxs is not None else None,
        mode,
    )


def information_impact(
    data: NDArray[np.floating],
    lags: list[int] | tuple[int, ...] | NDArray[np.integer] | None = None,
    target_idxs: tuple[int, ...] | None = None,
    source_idxs: tuple[int, ...] | None = None,
    mode: str = "node_to_system",
    model: str = "double_exp",
    horizon: str = "infinite",
) -> dict:
    """Compute Gaussian Information Impact, Asymptotic Information, and node roles in nats for ``(d, n_samples)`` time series.

    Parameters
    ----------
    data : NDArray[np.floating]
        Multivariate time series of shape ``(d, n_samples)``.
    lags : list[int] or tuple[int, ...] or NDArray[np.integer] or None, optional
        Non-negative integer lag steps to evaluate. Uses ``1..20`` when
        ``None``. Default is ``None``.
    target_idxs : tuple[int, ...] or None, optional
        Indices of target nodes to evaluate. Uses all ``d`` variables when
        ``None``. Default is ``None``.
    source_idxs : tuple[int, ...] or None, optional
        Indices of system variables paired with each target. Uses all ``d``
        variables when ``None``. Default is ``None``.
    mode : str, optional
        Direction of lagged mutual information: ``"node_to_system"`` (alias
        ``"source"``) or ``"system_to_node"`` (alias ``"sink"``). Default is
        ``"node_to_system"``.
    model : str, optional
        Decay curve model: ``"double_exp"``, ``"single_exp"``,
        ``"numerical"``, or ``"trapz"``. Default is ``"double_exp"``.
    horizon : str, default="infinite"
        Use `"infinite"` or `"finite"` for a continuous integral. For a
        unit-step sum from the first lag select `"discrete_infinite"` or
        `"discrete_finite"`. The finite sum includes the last lag. Numerical
        sums require consecutive lags and a finite horizon.

    Returns
    -------
    dict
        Result dictionary with keys ``"impact"`` (shape ``(n_targets,)`` in
        nats), ``"asymptotic"`` (shape ``(n_targets,)`` in nats), ``"roles"``
        (shape ``(n_targets,)`` in ``[-1, 1]``), ``"mi_curves"`` (shape
        ``(n_targets, n_lags)`` in nats), ``"fitted_curves"`` (shape
        ``(n_targets, n_lags)`` in nats), ``"mse"`` (shape ``(n_targets,)``),
        ``"params"`` (list of per-node fitted parameter lists), and
        ``"lags"`` (shape ``(n_lags,)`` as floats).
    """
    lag_list = list(range(1, 21)) if lags is None else _integer_lags(lags)
    return _core.impact.gaussian_information_impact(
        _f64_2d(data),
        lag_list,
        list(target_idxs) if target_idxs is not None else None,
        list(source_idxs) if source_idxs is not None else None,
        mode,
        model,
        horizon,
    )


def asymptotic_information(
    data: NDArray[np.floating],
    lags: list[int] | tuple[int, ...] | NDArray[np.integer] | None = None,
    target_idxs: tuple[int, ...] | None = None,
    source_idxs: tuple[int, ...] | None = None,
    mode: str = "node_to_system",
    model: str = "double_exp",
) -> NDArray[np.floating]:
    """Compute Gaussian Asymptotic Information in nats for ``(d, n_samples)`` time series.

    Parameters
    ----------
    data : NDArray[np.floating]
        Multivariate time series of shape ``(d, n_samples)``.
    lags : list[int] or tuple[int, ...] or NDArray[np.integer] or None, optional
        Non-negative integer lag steps to evaluate. Uses ``1..20`` when
        ``None``. Default is ``None``.
    target_idxs : tuple[int, ...] or None, optional
        Indices of target nodes to evaluate. Uses all ``d`` variables when
        ``None``. Default is ``None``.
    source_idxs : tuple[int, ...] or None, optional
        Indices of system variables paired with each target. Uses all ``d``
        variables when ``None``. Default is ``None``.
    mode : str, optional
        Direction of lagged mutual information: ``"node_to_system"`` (alias
        ``"source"``) or ``"system_to_node"`` (alias ``"sink"``). Default is
        ``"node_to_system"``.
    model : str, optional
        Decay curve model: ``"double_exp"``, ``"single_exp"``,
        ``"numerical"``, or ``"trapz"``. Default is ``"double_exp"``.

    Returns
    -------
    NDArray[np.floating]
        Asymptotic information floor ``omega_i`` of shape ``(n_targets,)`` in
        nats.
    """
    return information_impact(
        data,
        lags=lags,
        target_idxs=target_idxs,
        source_idxs=source_idxs,
        mode=mode,
        model=model,
    )["asymptotic"]
