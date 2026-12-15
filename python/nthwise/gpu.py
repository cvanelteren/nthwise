"""Experimental Rust rank counters for length-two, maximum-norm templates.

Build with the optional Cargo feature `gpu` to enable this module. The regular
`nthwise.knn` functions always keep their CPU implementation.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from . import _core
from .utils.utils import _real_array


def devices() -> list[str]:
    """List Metal or Vulkan GPUs. A CPU-only build returns an empty list."""
    return _core.gpu.devices() if hasattr(_core, "gpu") else []


def _series(values: ArrayLike) -> np.ndarray:
    x = np.asarray(_real_array(values, "Time series"), dtype=np.float64, order="C")
    if x.ndim != 1:
        raise ValueError("Expected a one-dimensional time series")
    return x


class TemplateCounter:
    """Reuse a sample entropy counter for multiple signals.

    Pass a name from `devices()` or leave the name unset to prefer a discrete
    GPU. Pass `"cpu"` to run the same rank-based algorithm on Rayon.
    The constructor raises RuntimeError if the requested backend is missing.
    Both paths use double precision for distances and integer match counts.
    """

    def __init__(self, device: str | None = None):
        if not hasattr(_core, "gpu"):
            raise RuntimeError("Rebuild nthwise with the optional 'gpu' Cargo feature")
        self._counter = _core.gpu.TemplateCounter(device)

    @property
    def device(self) -> str:
        """Name of the adapter actually used, or `cpu`."""
        return self._counter.device

    def sample_entropy(
        self, data: ArrayLike, r: float = 0.2, normalize_r: bool = True
    ) -> float:
        """Sample entropy in nats for one series with m=2 and maximum norm.

        Uses a population-standardized series by default. Pass normalize_r=False
        for a tolerance in the input units. Self-matches are excluded.
        """
        return self._counter.sample_entropy(_series(data), float(r), bool(normalize_r))

    def cross_sample_entropy(self, x: ArrayLike, y: ArrayLike, r: float = 0.2) -> float:
        """Cross-sample entropy in nats for m=2 and maximum norm.

        Each series is standardized separately. The series must have equal
        lengths. All cross-series matches count, including aligned starts.
        """
        return self._counter.cross_sample_entropy(_series(x), _series(y), float(r))
