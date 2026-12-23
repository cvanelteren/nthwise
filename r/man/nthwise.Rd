\name{nthwise}
\alias{nthwise}
\alias{nthwise_version}
\alias{lattice_single}
\alias{lattice_product}
\alias{lattice_mobius_inversion}
\alias{discrete_dist}
\alias{discrete_construct_joint_dist}
\alias{discrete_shannon_entropy}
\alias{discrete_conditional_entropy}
\alias{discrete_mutual_information}
\alias{discrete_conditional_mutual_information}
\alias{discrete_kl_divergence}
\alias{discrete_total_correlation}
\alias{discrete_delta_k}
\alias{discrete_s_information}
\alias{discrete_dual_total_correlation}
\alias{discrete_o_information}
\alias{discrete_description_complexity}
\alias{discrete_co_information}
\alias{discrete_tse_complexity}
\alias{discrete_connected_information}
\alias{discrete_ped}
\alias{discrete_pid}
\alias{discrete_phiid}
\alias{discrete_gid}
\alias{discrete_idep_pid}
\alias{discrete_lz_complexity}
\alias{discrete_lz_mutual_information}
\alias{discrete_miller_madow_entropy}
\alias{discrete_grassberger_entropy}
\alias{discrete_chao_shen_entropy}
\alias{discrete_panzeri_treves_mi}
\alias{gaussian_estimate_covariance}
\alias{gaussian_covariance_to_correlation}
\alias{gaussian_correlation_to_mi}
\alias{gaussian_copula_transform}
\alias{gaussian_differential_entropy}
\alias{gaussian_local_differential_entropy}
\alias{gaussian_conditional_entropy}
\alias{gaussian_mutual_information}
\alias{gaussian_conditional_mutual_information}
\alias{gaussian_kl_divergence}
\alias{gaussian_total_correlation}
\alias{gaussian_delta_k}
\alias{gaussian_s_information}
\alias{gaussian_dual_total_correlation}
\alias{gaussian_o_information}
\alias{gaussian_description_complexity}
\alias{gaussian_co_information}
\alias{gaussian_tse_complexity}
\alias{gaussian_connected_information}
\alias{gaussian_ped}
\alias{gaussian_pid}
\alias{gaussian_phiid}
\alias{gaussian_gid}
\alias{gaussian_idep_pid}
\alias{gaussian_irreducible_synergy}
\alias{gaussian_simulated_annealing}
\alias{knn_differential_entropy}
\alias{knn_conditional_entropy}
\alias{knn_mutual_information}
\alias{knn_conditional_mutual_information}
\alias{knn_kl_divergence}
\alias{knn_total_correlation}
\alias{knn_dual_total_correlation}
\alias{knn_s_information}
\alias{knn_o_information}
\alias{knn_description_complexity}
\alias{knn_co_information}
\alias{knn_ped}
\alias{knn_pid}
\alias{knn_phiid}
\alias{knn_idep_pid}
\alias{knn_sample_entropy}
\alias{knn_cross_sample_entropy}
\alias{neural_flow_new}
\alias{neural_flow_fit}
\alias{neural_flow_log_prob}
\alias{neural_flow_evaluate}
\alias{neural_flow_sample}
\alias{neural_differential_entropy}
\alias{neural_mutual_information}
\alias{neural_total_correlation}
\alias{neural_o_information}
\alias{neural_pid}
\alias{mixed_shannon_entropy}
\alias{mixed_conditional_entropy}
\alias{mixed_mutual_information}
\alias{mixed_conditional_mutual_information}
\alias{mixed_total_correlation}
\alias{mixed_dual_total_correlation}
\alias{mixed_s_information}
\alias{mixed_o_information}
\alias{mixed_pid}
\alias{mixed_idep_pid}
\alias{impact_fit_decay_curve}
\alias{impact_fit_decay_matrix}
\alias{impact_node_roles}
\alias{impact_exact_markov_decay}
\alias{impact_exact_markov}
\alias{impact_discrete_decay}
\alias{impact_discrete}
\alias{impact_gaussian_decay}
\alias{impact_gaussian}
\alias{epid_acib_embedding}
\alias{epid_cap_cardinality}
\alias{epid_pair}
\alias{epid_network}
\title{High-Speed Multivariate Information Theory in Rust}
\description{
R bindings to the Rust \code{nthwise} core library through its C99 FFI.
Provides discrete, Gaussian, KNN, normalizing-flow neural, and mixed estimators
for Shannon information measures, higher-order interactions, Partial
Information Decomposition (PID, PED, GID, PhiID, I_dep), dynamical Information
Impact, and embedding-based PID (ePID).
}
\details{
All variable indices follow standard 1-based R indexing. Observation matrices
for discrete, Gaussian, KNN, mixed, impact, and ePID estimators have shape
\code{(n_vars, n_samples)}, while normalizing-flow neural estimators expect
\code{(n_samples, n_vars)}.
}
\value{
Numeric scalars, named vectors, matrices, or lists depending on the estimator.
}
\examples{
\dontrun{
states <- matrix(c(0,0,0, 0,1,1, 1,0,1, 1,1,0), nrow = 4, byrow = TRUE)
xor_dist <- discrete_dist(states, rep(0.25, 4))
discrete_idep_pid(1L, 2L, 3L, xor_dist)
}
}
