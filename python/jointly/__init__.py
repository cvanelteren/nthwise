"""
jointly: Multivariate information theory in Rust with Python bindings,
covering discrete, Gaussian, KNN, neural, and mixed estimators.
"""

__version__ = "0.1.0"

from . import discrete
from . import gaussian
from . import knn
from . import mixed
from . import neural
from . import lattices
from . import utils

__all__ = [
    "discrete",
    "gaussian",
    "knn",
    "neural",
    "mixed",
    "lattices",
    "utils",
    "__version__",
]
