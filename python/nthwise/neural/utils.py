"""Normalizing-flow initialization, training, and evaluation helpers in nats."""

from __future__ import annotations

from typing import Any
import numpy as np

from .. import _core
from .._typing import NDArray
from ..utils.utils import _real_array

NormalizingFlow = _core.neural.NormalizingFlow


def _to_f64_2d(data: Any) -> NDArray[np.float64]:
    if hasattr(data, "detach"):
        arr = _real_array(data.detach().cpu().numpy(), "Flow input")
    else:
        arr = _real_array(data, "Flow input")
    if arr.ndim == 1:
        arr = arr[:, None]
    arr = np.ascontiguousarray(arr, dtype=np.float64)
    if arr.ndim != 2 or not arr.size or not np.isfinite(arr).all():
        raise ValueError("Flows require nonempty, finite sample-by-variable arrays")
    return arr


def initialize_flow(
    dim: int,
    dim_context: int = 0,
    num_layers: int = 3,
    hidden_features: int = 32,
    dropout_probability: float = 0.0,
    seed: int = 0,
) -> NormalizingFlow:
    """Create a normalizing flow for `dim`-dimensional continuous data.

    Stacks `num_layers` pairs of monotonic elementwise warps and masked affine
    autoregressive layers mapping `(n_samples, dim)` inputs to a standard
    normal base distribution.

    Parameters
    ----------
    dim : int
        Feature dimension of the modeled random vector.
    dim_context : int, default=0
        Feature dimension of the conditioning context vector. Use `0` for an
        unconditional flow.
    num_layers : int, default=3
        Number of warp and MADE transform blocks.
    hidden_features : int, default=32
        Hidden layer width of each MADE network.
    dropout_probability : float, default=0.0
        Must be zero. The implemented flow has no dropout layers.
    seed : int, default=0
        Random seed for weight initialization.

    Returns
    -------
    flow : NormalizingFlow
        Untrained normalizing flow instance.
    """
    return NormalizingFlow(
        dim=dim,
        dim_context=dim_context,
        num_layers=num_layers,
        hidden_features=hidden_features,
        dropout_probability=float(dropout_probability),
        seed=seed,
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
    """Train a normalizing flow in place on `(n_samples, d)` data by minimizing negative log-likelihood in nats.

    Parameters
    ----------
    flow : NormalizingFlow
        Normalizing flow instance to train in place.
    data : array_like
        Training samples of shape `(n_samples, d)` or `(n_samples,)`. Accepts
        NumPy arrays, sequences, or PyTorch tensors.
    context : array_like or None, default=None
        Optional conditioning context of shape `(n_samples, d_context)` or
        `(n_samples,)`. Required when `flow.dim_context > 0`.
    batch_size : int, default=256
        Mini-batch size for Adam optimization.
    lr : float, default=5e-3
        Learning rate for Adam.
    num_epochs : int, default=60
        Maximum number of training epochs.
    weight_decay : float, default=1e-5
        L2 weight decay penalty on flow parameters.
    convergence_threshold : float, default=0.0
        Early-stopping threshold on the exponential moving coefficient of
        variation of the standardized training loss. Set `0.0` to disable early stopping.
    alpha : float, default=0.1
        Smoothing factor for the running loss mean and variance used in early
        stopping.
    verbose : bool, default=False
        Verbosity flag passed to the training configuration.
    seed : int, default=0
        Random seed for mini-batch shuffling.

    Returns
    -------
    flow : NormalizingFlow
        The trained normalizing flow instance.
    """
    d_arr = _to_f64_2d(data)
    c_arr = _to_f64_2d(context) if context is not None else None
    flow.fit(
        d_arr,
        c_arr,
        batch_size=batch_size,
        lr=float(lr),
        num_epochs=num_epochs,
        weight_decay=float(weight_decay),
        convergence_threshold=float(convergence_threshold),
        alpha=float(alpha),
        verbose=bool(verbose),
        seed=seed,
    )
    return flow


def evaluate_flow(
    flow: NormalizingFlow,
    data: Any,
    context: Any = None,
) -> tuple[NDArray[np.floating], float]:
    """Evaluate negative log-density `-log p(x | context)` in nats on `(n_samples, d)` data.

    Parameters
    ----------
    flow : NormalizingFlow
        Trained normalizing flow instance.
    data : array_like
        Evaluation samples of shape `(n_samples, d)` or `(n_samples,)`.
    context : array_like or None, default=None
        Optional conditioning context of shape `(n_samples, d_context)` or
        `(n_samples,)`.

    Returns
    -------
    ptw : NDArray[np.floating]
        1D array of pointwise negative log-densities of shape `(n_samples,)`
        in nats.
    avg : float
        Mean negative log-density in nats.
    """
    d_arr = _to_f64_2d(data)
    c_arr = _to_f64_2d(context) if context is not None else None
    return flow.evaluate(d_arr, c_arr)
