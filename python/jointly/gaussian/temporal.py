from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from .. import _core
from .utils import _f64_2d


def construct_csd_tensor(
    idxs: tuple[int, ...], data: NDArray[np.floating], fs: int = 1, nperseg: int = 1024
) -> tuple[NDArray[np.complexfloating], NDArray[np.floating]]:
    return _core.gaussian.construct_csd_tensor(
        list(idxs), _f64_2d(data), float(fs), int(nperseg)
    )


def differential_entropy_rate(
    idxs: tuple[int, ...],
    data: NDArray[np.floating],
    fs: int = 1,
    nperseg: int = 1024,
) -> tuple[NDArray[np.floating], float]:
    return _core.gaussian.differential_entropy_rate(
        list(idxs), _f64_2d(data), float(fs), int(nperseg)
    )


def mutual_information_rate(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    data: NDArray[np.floating],
    fs: int = 1,
    nperseg: int = 1024,
) -> tuple[NDArray[np.floating], float]:
    return _core.gaussian.mutual_information_rate(
        list(idxs_x), list(idxs_y), _f64_2d(data), float(fs), int(nperseg)
    )


def total_correlation_rate(
    idxs: tuple[int, ...],
    data: NDArray[np.floating],
    fs: int = 1,
    nperseg: int = 1024,
) -> tuple[NDArray[np.floating], float]:
    return _core.gaussian.total_correlation_rate(
        list(idxs), _f64_2d(data), float(fs), int(nperseg)
    )


def k_wms_rate(
    idxs: tuple[int, ...],
    k: int,
    data: NDArray[np.floating],
    fs: int = 1,
    nperseg: int = 1024,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    return _core.gaussian.k_wms_rate(
        list(idxs), int(k), _f64_2d(data), float(fs), int(nperseg)
    )


def s_information_rate(
    idxs: tuple[int, ...],
    data: NDArray[np.floating],
    fs: int = 1,
    nperseg: int = 1024,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    return _core.gaussian.s_information_rate(
        list(idxs), _f64_2d(data), float(fs), int(nperseg)
    )


def dual_total_correlation_rate(
    idxs: tuple[int, ...],
    data: NDArray[np.floating],
    fs: int = 1,
    nperseg: int = 1024,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    return _core.gaussian.dual_total_correlation_rate(
        list(idxs), _f64_2d(data), float(fs), int(nperseg)
    )


def o_information_rate(
    idxs: tuple[int, ...],
    data: NDArray[np.floating],
    fs: int = 1,
    nperseg: int = 1024,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    return _core.gaussian.o_information_rate(
        list(idxs), _f64_2d(data), float(fs), int(nperseg)
    )


def fftfreqs_hz(nperseg: int, fs: int) -> NDArray[np.floating]:
    return _core.gaussian.fftfreqs_hz(int(nperseg), float(fs))
