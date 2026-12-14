"""Multivariate information theory in Rust with Python bindings.

Exposes discrete, Gaussian, KNN, neural, mixed, EPID, impact, and lattice modules.
The optional gpu module provides an experimental sample entropy counter.
"""

from typing import TYPE_CHECKING as _TYPE_CHECKING

if _TYPE_CHECKING:
    from . import (
        discrete,
        epid,
        gaussian,
        gpu,
        impact,
        knn,
        lattices,
        mixed,
        neural,
        utils,
    )
    from .citation import cite

    __version__: str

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


def __getattr__(name: str):
    """Load each estimator family and the package metadata on first access."""
    value: object
    if name == "__version__":
        from importlib.metadata import version

        value = version(__name__)
    elif name == "cite":
        from .citation import cite

        value = cite
    elif name in __all__ or name in {"_core", "citation"}:
        from importlib import import_module

        value = import_module(f".{name}", __name__)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()).union(__all__, {"citation"}))
