"""Information-theoretic estimators in nats for mixed discrete and continuous data.

Exposes Shannon measures, multivariate mutual information, information
decompositions, alpha-synergy spectra, and temporal measures.

The default ``gaussian`` estimator fits a Gaussian separately for each
requested marginal. For multimodal data, the resulting MI can exceed
the entropy of the discrete input. Use ``gaussian_mixture`` to fit a Gaussian
per complete discrete state and sum their weighted densities when dropping
discrete rows. Both modes require a nonsingular covariance in every fitted
state. The KNN estimator reduces k in small states and needs at least two
observations per fitted state. A block with shape (0, n_samples) is empty.
"""

from .shannon import (
    shannon_entropy,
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
    description_complexity,
    co_information,
    tse_complexity,
    connected_information,
)
from .decompositions import (
    partial_entropy_decomposition,
    partial_information_decomposition,
    integrated_information_decomposition,
    generalized_information_decomposition,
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
    shannon_entropy_rate,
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
    "shannon_entropy",
    "conditional_entropy",
    "mutual_information",
    "conditional_mutual_information",
    "kullback_leibler_divergence",
    "total_correlation",
    "dual_total_correlation",
    "s_information",
    "o_information",
    "description_complexity",
    "co_information",
    "tse_complexity",
    "connected_information",
    "partial_entropy_decomposition",
    "partial_information_decomposition",
    "integrated_information_decomposition",
    "generalized_information_decomposition",
    "representational_complexity",
    "idep_partial_information_decomposition",
    "alpha_synergistic_entropy",
    "partial_entropy_spectra",
    "partial_kullback_leibler_spectra",
    "partial_total_correlation_spectra",
    "partial_information_spectra",
    "shannon_entropy_rate",
    "mutual_information_rate",
    "total_correlation_rate",
    "dual_total_correlation_rate",
    "s_information_rate",
    "o_information_rate",
    "information_decay",
    "information_impact",
    "asymptotic_information",
]
