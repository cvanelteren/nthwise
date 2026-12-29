"""K-nearest-neighbor (KNN) information theory estimators for continuous data in nats.

Density and KSG estimates require positive finite joint neighbor radii.
Coincident observations can violate this condition. A positive radius with
tied neighbors uses strict counts in KSG-1 and inclusive projected counts
in KSG-2. Empty groups contribute zero entropy and mutual information.
"""

from .shannon import (
    differential_entropy,
    conditional_entropy,
    mutual_information,
    mutual_information_1,
    mutual_information_2,
    conditional_mutual_information,
    kullback_leibler_divergence,
)
from .multivariate_mi import (
    total_correlation,
    total_correlation_1,
    total_correlation_2,
    dual_total_correlation,
    s_information,
    o_information,
    description_complexity,
    co_information,
    tse_complexity,
    connected_information,
)
from .decompositions import (
    local_precompute_sources,
    partial_entropy_decomposition,
    partial_information_decomposition,
    generalized_information_decomposition,
    integrated_information_decomposition,
    representational_complexity,
    idep_partial_information_decomposition,
)
from .alpha_synergy import (
    alpha_synergistic_entropy,
    partial_entropy_spectra,
    partial_kullback_leibler_spectra,
    partial_total_correlation_spectra,
    partial_information_spectra,
)
from .temporal import (
    TransferEntropyResult,
    sample_entropy,
    cross_sample_entropy,
    differential_entropy_rate,
    mutual_information_rate,
    total_correlation_rate,
    dual_total_correlation_rate,
    s_information_rate,
    o_information_rate,
    information_decay,
    information_impact,
    asymptotic_information,
    transfer_entropy,
)

__all__ = [
    "TransferEntropyResult",
    "differential_entropy",
    "conditional_entropy",
    "mutual_information",
    "mutual_information_1",
    "mutual_information_2",
    "conditional_mutual_information",
    "kullback_leibler_divergence",
    "total_correlation",
    "total_correlation_1",
    "total_correlation_2",
    "dual_total_correlation",
    "s_information",
    "o_information",
    "description_complexity",
    "co_information",
    "tse_complexity",
    "connected_information",
    "local_precompute_sources",
    "partial_entropy_decomposition",
    "partial_information_decomposition",
    "generalized_information_decomposition",
    "integrated_information_decomposition",
    "representational_complexity",
    "idep_partial_information_decomposition",
    "alpha_synergistic_entropy",
    "partial_entropy_spectra",
    "partial_kullback_leibler_spectra",
    "partial_total_correlation_spectra",
    "partial_information_spectra",
    "sample_entropy",
    "cross_sample_entropy",
    "differential_entropy_rate",
    "mutual_information_rate",
    "total_correlation_rate",
    "dual_total_correlation_rate",
    "s_information_rate",
    "o_information_rate",
    "information_decay",
    "information_impact",
    "asymptotic_information",
    "transfer_entropy",
]


def __getattr__(name: str):
    # Only the public tree helpers in knn.utils need scipy.spatial.
    if name == "utils":
        from importlib import import_module

        return import_module(".utils", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()).union({"utils"}))
