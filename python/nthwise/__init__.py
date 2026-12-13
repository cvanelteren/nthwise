"""Multivariate information theory in Rust with Python bindings.

Exposes discrete, Gaussian, KNN, neural, mixed, EPID, impact, and lattice modules.
The optional gpu module provides an experimental sample entropy counter.
"""

from importlib.metadata import version as _version

from . import discrete, epid, gaussian, gpu, impact, knn, lattices, mixed, neural, utils
from .citation import cite

__version__ = _version("nthwise")

__all__ = [
    "__version__",
    "cite",
    "discrete",
    "epid",
    "gaussian",
    "gpu",
    "impact",
    "knn",
    "lattices",
    "mixed",
    "neural",
    "utils",
]
