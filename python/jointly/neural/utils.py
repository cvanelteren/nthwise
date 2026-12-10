from __future__ import annotations

from typing import Any
import numpy as np
from numpy.typing import NDArray
from .. import _core

NormalizingFlow = _core.neural.NormalizingFlow


def _to_f64_2d(data: Any) -> NDArray[np.float64]:
    if hasattr(data, "detach"):
        arr = data.detach().cpu().numpy()
    else:
        arr = np.asarray(data)
    if arr.ndim == 1:
        arr = arr[:, None]
    return np.ascontiguousarray(arr, dtype=np.float64)


def initialize_flow(
    dim: int,
    dim_context: int = 0,
    num_layers: int = 3,
    hidden_features: int = 32,
    dropout_probability: float = 0.0,
    seed: int = 0,
) -> NormalizingFlow:
    return NormalizingFlow(
        dim=int(dim),
        dim_context=int(dim_context),
        num_layers=int(num_layers),
        hidden_features=int(hidden_features),
        dropout_probability=float(dropout_probability),
        seed=int(seed),
    )


def train_flow(
    flow: NormalizingFlow,
    data: Any,
    context: Any = None,
    batch_size: int = 256,
    lr: float = 5e-3,
    num_epochs: int = 60,
    weight_decay: float = 1e-5,
    convergence_threshold: float = 0.0,
    alpha: float = 0.1,
    verbose: bool = False,
    seed: int = 0,
) -> NormalizingFlow:
    d_arr = _to_f64_2d(data)
    c_arr = _to_f64_2d(context) if context is not None else None
    flow.fit(
        d_arr,
        c_arr,
        batch_size=int(batch_size),
        lr=float(lr),
        num_epochs=int(num_epochs),
        weight_decay=float(weight_decay),
        convergence_threshold=float(convergence_threshold),
        alpha=float(alpha),
        verbose=bool(verbose),
        seed=int(seed),
    )
    return flow


def evaluate_flow(
    flow: NormalizingFlow,
    data: Any,
    context: Any = None,
) -> tuple[NDArray[np.floating], float]:
    d_arr = _to_f64_2d(data)
    c_arr = _to_f64_2d(context) if context is not None else None
    return flow.evaluate(d_arr, c_arr)
