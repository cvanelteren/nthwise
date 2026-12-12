"""Multivariate information theory in Rust with Python bindings.

Exposes discrete, Gaussian, KNN, neural, mixed, EPID, impact, and lattice modules.
The optional gpu module provides an experimental sample entropy counter.
"""

__version__ = "0.1.1"

from . import discrete, epid, gaussian, gpu, impact, knn, lattices, mixed, neural, utils

__all__ = [
    "__version__",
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
