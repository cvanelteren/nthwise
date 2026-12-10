"""Multivariate information theory in Rust with Python bindings.

Exposes discrete, Gaussian, KNN, neural, mixed, EPID, impact, and lattice modules.
"""

__version__ = "0.1.1"

from . import discrete
from . import epid
from . import gaussian
from . import knn
from . import mixed
from . import neural
from . import impact
from . import lattices
from . import utils

__all__ = [
    "discrete",
    "epid",
    "gaussian",
    "knn",
    "neural",
    "mixed",
    "impact",
    "lattices",
    "utils",
    "__version__",
]
