"""NumPy array annotations for all supported runtime versions."""

try:
    from numpy.typing import NDArray
except ImportError:
    # NumPy 1.20 includes numpy.typing but lacks NDArray and cannot
    # subscript ndarray or dtype directly. Keep get_type_hints usable.
    from types import GenericAlias
    from typing import Any, TypeVar

    import numpy as np

    _Scalar_co = TypeVar("_Scalar_co", bound=np.generic, covariant=True)
    NDArray = GenericAlias(np.ndarray, (Any, GenericAlias(np.dtype, _Scalar_co)))

__all__ = ["NDArray"]
