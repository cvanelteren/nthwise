"""Normalizing-flow information-theoretic estimators in nats for continuous data.

Exposes flow lifecycle helpers, Shannon measures, multivariate mutual
information, information decompositions, alpha-synergy spectra, and temporal
measures on arrays of shape `(n_samples, d)`.

Entropy estimates are sample means of negative log likelihood. Use independent
`data_test` observations to estimate cross entropy on held-out data. Direct
MI uses a conditional flow. Entropy decompositions use separately fitted
marginals and joints, so their finite-sample MI estimates may differ.
"""

from .utils import initialize_flow, train_flow, evaluate_flow, NormalizingFlow
from .shannon import (
    differential_entropy,
    conditional_entropy,
    mutual_information,
    conditional_mutual_information,
    kullback_leibler_divergence,
)
from .multivariate_mi import (
    total_correlation,
    dual_total_correlation,
    s_information,
    o_information,
    higher_order_information,
    description_complexity,
    co_information,
    tse_complexity,
    connected_information,
)
from .decompositions import (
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
    differential_entropy_rate,
    mutual_information_rate,
    total_correlation_rate,
    dual_total_correlation_rate,
    s_information_rate,
    o_information_rate,
    information_decay,
    information_impact,
    asymptotic_information,
)

__all__ = [
    "NormalizingFlow",
    "initialize_flow",
    "train_flow",
    "evaluate_flow",
    "differential_entropy",
    "conditional_entropy",
    "mutual_information",
    "conditional_mutual_information",
    "kullback_leibler_divergence",
    "total_correlation",
    "dual_total_correlation",
    "s_information",
    "o_information",
    "higher_order_information",
    "description_complexity",
    "co_information",
    "tse_complexity",
    "connected_information",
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
    "differential_entropy_rate",
    "mutual_information_rate",
    "total_correlation_rate",
    "dual_total_correlation_rate",
    "s_information_rate",
    "o_information_rate",
    "information_decay",
    "information_impact",
    "asymptotic_information",
]
