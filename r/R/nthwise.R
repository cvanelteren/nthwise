# Idiomatic R wrappers around the nthwise C99 FFI.
# Copyright 2026 Casper van Elteren. Licensed under Apache-2.0.

nthwise_version <- function() {
  .Call(r_nthwise_version)
}

# =========================================================================
# Lattices
# =========================================================================

lattice_single <- function(num_inputs) {
  .Call(r_lattice_single, as.integer(num_inputs))
}

lattice_product <- function(num_inputs, num_target) {
  .Call(r_lattice_product, as.integer(num_inputs), as.integer(num_target))
}

lattice_mobius_inversion <- function(lattice, total_info) {
  ptr <- if (is.list(lattice)) lattice$ptr else lattice
  vals <- if (is.matrix(total_info)) matrix(as.numeric(total_info), nrow = nrow(total_info), ncol = ncol(total_info)) else as.numeric(total_info)
  .Call(r_lattice_mobius, ptr, vals)
}

.nthwise_rep_complexity <- function(avg, comparator = "min") {
  use_max <- identical(comparator, "max") || identical(comparator, max)
  if (!use_max && !(identical(comparator, "min") || identical(comparator, min))) {
    stop("comparator must be 'min'/min or 'max'/max")
  }
  .Call(r_representational_complexity, avg, as.logical(use_max))
}

.nthwise_neural_cfg <- function(num_layers, hidden_features, batch_size, lr, num_epochs, seed) {
  c(
    as.numeric(num_layers),
    as.numeric(hidden_features),
    as.numeric(batch_size),
    as.numeric(lr),
    as.numeric(num_epochs),
    as.numeric(seed)
  )
}

# =========================================================================
# Discrete
# =========================================================================

discrete_dist <- function(states, probs) {
  .Call(r_discrete_dist_new, as.matrix(states), as.numeric(probs))
}

discrete_construct_joint_dist <- function(data) {
  .Call(r_discrete_construct_joint, as.matrix(data))
}

discrete_shannon_entropy <- function(dist) {
  .Call(r_discrete_shannon_entropy, dist)
}

discrete_conditional_entropy <- function(idxs_x, idxs_y, dist) {
  .Call(r_discrete_conditional_entropy, as.integer(idxs_x), as.integer(idxs_y), dist)
}

discrete_mutual_information <- function(idxs_x, idxs_y, dist) {
  .Call(r_discrete_mutual_information, as.integer(idxs_x), as.integer(idxs_y), dist)
}

discrete_conditional_mutual_information <- function(idxs_x, idxs_y, idxs_z, dist) {
  .Call(
    r_discrete_conditional_mutual_information,
    as.integer(idxs_x), as.integer(idxs_y), as.integer(idxs_z), dist
  )
}

discrete_kl_divergence <- function(post, prior) {
  .Call(r_discrete_kl_divergence, post, prior)
}

discrete_total_correlation <- function(dist) {
  .Call(r_discrete_total_correlation, dist)
}

discrete_delta_k <- function(k, dist) {
  .Call(r_discrete_delta_k, as.integer(k), dist)
}

discrete_s_information <- function(dist) {
  .Call(r_discrete_s_information, dist)
}

discrete_dual_total_correlation <- function(dist) {
  .Call(r_discrete_dual_total_correlation, dist)
}

discrete_o_information <- function(dist) {
  .Call(r_discrete_o_information, dist)
}

discrete_description_complexity <- function(dist) {
  .Call(r_discrete_description_complexity, dist)
}

discrete_co_information <- function(dist) {
  .Call(r_discrete_co_information, dist)
}

discrete_tse_complexity <- function(dist, num_samples = 100L, seed = 0L) {
  .Call(r_discrete_tse_complexity, dist, as.integer(num_samples), as.integer(seed))
}

discrete_connected_information <- function(dist, maximum_order = NULL) {
  mo <- if (is.null(maximum_order)) NULL else as.integer(maximum_order)
  .Call(r_discrete_connected_information, dist, mo)
}

discrete_ped <- function(dist, redundancy_function = "hmin") {
  .Call(r_discrete_ped, dist, as.character(redundancy_function))
}

discrete_pid <- function(inputs, target, dist, redundancy_function = "imin") {
  .Call(
    r_discrete_pid,
    as.integer(inputs), as.integer(target), dist, as.character(redundancy_function)
  )
}

discrete_phiid <- function(inputs, target, dist, redundancy_function = "mmi") {
  .Call(
    r_discrete_phiid,
    as.integer(inputs), as.integer(target), dist, as.character(redundancy_function)
  )
}

discrete_gid <- function(post, prior, redundancy_function = "hmin") {
  .Call(r_discrete_gid, post, prior, as.character(redundancy_function))
}

discrete_idep_pid <- function(input_0, input_1, target, dist) {
  .Call(
    r_discrete_idep_pid,
    as.integer(input_0), as.integer(input_1), as.integer(target), dist
  )
}

discrete_lz_complexity <- function(seq) {
  .Call(r_discrete_lz_complexity, as.integer(seq))
}

discrete_lz_mutual_information <- function(x, y) {
  .Call(r_discrete_lz_mi, as.integer(x), as.integer(y))
}

discrete_miller_madow_entropy <- function(data) {
  .Call(r_discrete_miller_madow, as.matrix(data))
}

discrete_grassberger_entropy <- function(data) {
  .Call(r_discrete_grassberger, as.matrix(data))
}

discrete_chao_shen_entropy <- function(data) {
  .Call(r_discrete_chao_shen, as.matrix(data))
}

discrete_panzeri_treves_mi <- function(idxs_x, idxs_y, data) {
  .Call(r_discrete_panzeri_treves_mi, as.integer(idxs_x), as.integer(idxs_y), as.matrix(data))
}

discrete_representational_complexity <- function(avg, comparator = "min") {
  .nthwise_rep_complexity(avg, comparator)
}

discrete_alpha_synergistic_entropy <- function(dist, alpha, num_samples = NULL, definition = "min", seed = 0L) {
  ns <- if (is.null(num_samples)) NULL else as.integer(num_samples)
  .Call(r_discrete_alpha_synergistic_entropy, dist, as.integer(alpha), ns, as.character(definition), as.integer(seed))
}

discrete_partial_entropy_spectra <- function(dist, num_samples = NULL, definition = "min", seed = 0L) {
  ns <- if (is.null(num_samples)) NULL else as.integer(num_samples)
  .Call(r_discrete_partial_entropy_spectra, dist, ns, as.character(definition), as.integer(seed))
}

discrete_partial_kl_spectra <- function(post, prior, num_samples = NULL, definition = "min", seed = 0L) {
  ns <- if (is.null(num_samples)) NULL else as.integer(num_samples)
  .Call(r_discrete_partial_kl_spectra, post, prior, ns, as.character(definition), as.integer(seed))
}

discrete_partial_tc_spectra <- function(dist, num_samples = NULL, definition = "min", seed = 0L) {
  ns <- if (is.null(num_samples)) NULL else as.integer(num_samples)
  .Call(r_discrete_partial_tc_spectra, dist, ns, as.character(definition), as.integer(seed))
}

discrete_partial_info_spectra <- function(inputs, target, dist, num_samples = NULL, definition = "min", seed = 0L) {
  ns <- if (is.null(num_samples)) NULL else as.integer(num_samples)
  .Call(r_discrete_partial_info_spectra, as.integer(inputs), as.integer(target), dist, ns, as.character(definition), as.integer(seed))
}

discrete_conditional_lz_complexity <- function(x, y) {
  .Call(r_discrete_cond_lz_complexity, as.integer(x), as.integer(y))
}

discrete_cross_lz_complexity <- function(x, y, method = "lz78") {
  .Call(r_discrete_cross_lz_complexity, as.integer(x), as.integer(y), as.character(method))
}

discrete_lz_total_correlation <- function(data) {
  .Call(r_discrete_lz_tc, as.matrix(data))
}

discrete_lz_delta_k <- function(k, data) {
  .Call(r_discrete_lz_delta_k, as.integer(k), as.matrix(data))
}

discrete_lz_dual_total_correlation <- function(data) {
  .Call(r_discrete_lz_dtc, as.matrix(data))
}

discrete_lz_s_information <- function(data) {
  .Call(r_discrete_lz_sinfo, as.matrix(data))
}

discrete_lz_o_information <- function(data) {
  .Call(r_discrete_lz_oinfo, as.matrix(data))
}

discrete_maxent_dist <- function(dist, marginal_constraints = NULL, order = NULL, max_iters = 1000L, tol = 1e-8) {
  ord <- if (is.null(order)) NULL else as.integer(order)
  .Call(r_discrete_maxent_dist, dist, marginal_constraints, ord, as.integer(max_iters), as.numeric(tol))
}

discrete_information_decay <- function(data, lags = 0:15, target_idxs = NULL, source_idxs = NULL, mode = "node_to_system", bias_correction = FALSE) {
  impact_discrete_decay(data, lags = lags, target_idxs = target_idxs, source_idxs = source_idxs, mode = mode, bias_correction = bias_correction)
}

discrete_information_impact <- function(data, lags = 0:15, target_idxs = NULL, source_idxs = NULL, mode = "node_to_system", model = "double_exp", horizon = "infinite", bias_correction = FALSE) {
  impact_discrete(data, lags = lags, target_idxs = target_idxs, source_idxs = source_idxs, mode = mode, model = model, horizon = horizon, bias_correction = bias_correction)
}

discrete_asymptotic_information <- function(data, lags = 0:15, target_idxs = NULL, source_idxs = NULL, mode = "node_to_system", model = "double_exp", bias_correction = FALSE) {
  .Call(
    r_impact_discrete_asymptotic,
    as.matrix(data), as.integer(lags), target_idxs, source_idxs,
    as.character(mode), as.character(model), as.logical(bias_correction)
  )
}

# =========================================================================
# Gaussian
# =========================================================================

gaussian_estimate_covariance <- function(data) {
  .Call(r_gaussian_estimate_cov, as.matrix(data))
}

gaussian_covariance_to_correlation <- function(cov) {
  .Call(r_gaussian_cov_to_corr, as.matrix(cov))
}

gaussian_correlation_to_mi <- function(cov) {
  .Call(r_gaussian_corr_to_mi, as.matrix(cov))
}

gaussian_copula_transform <- function(data) {
  .Call(r_gaussian_copula, as.matrix(data))
}

gaussian_differential_entropy <- function(cov, idxs = NULL) {
  .Call(r_gaussian_diff_ent, as.matrix(cov), idxs)
}

gaussian_local_differential_entropy <- function(data, cov = NULL, idxs = NULL) {
  cm <- if (is.null(cov)) NULL else as.matrix(cov)
  .Call(r_gaussian_local_diff_ent, as.matrix(data), cm, idxs)
}

gaussian_conditional_entropy <- function(idxs_x, idxs_y, cov) {
  .Call(r_gaussian_cond_ent, as.integer(idxs_x), as.integer(idxs_y), as.matrix(cov))
}

gaussian_mutual_information <- function(idxs_x, idxs_y, cov) {
  .Call(r_gaussian_mi, as.integer(idxs_x), as.integer(idxs_y), as.matrix(cov))
}

gaussian_conditional_mutual_information <- function(idxs_x, idxs_y, idxs_z, cov) {
  .Call(
    r_gaussian_cmi,
    as.integer(idxs_x), as.integer(idxs_y), as.integer(idxs_z), as.matrix(cov)
  )
}

gaussian_kl_divergence <- function(cov_posterior, cov_prior, mu_posterior = NULL, mu_prior = NULL) {
  .Call(r_gaussian_kl, as.matrix(cov_posterior), as.matrix(cov_prior), mu_posterior, mu_prior)
}

gaussian_total_correlation <- function(cov, idxs = NULL) {
  .Call(r_gaussian_tc, as.matrix(cov), idxs)
}

gaussian_delta_k <- function(k, cov, idxs = NULL) {
  .Call(r_gaussian_delta_k, as.integer(k), as.matrix(cov), idxs)
}

gaussian_s_information <- function(cov, idxs = NULL) {
  .Call(r_gaussian_sinfo, as.matrix(cov), idxs)
}

gaussian_dual_total_correlation <- function(cov, idxs = NULL) {
  .Call(r_gaussian_dtc, as.matrix(cov), idxs)
}

gaussian_o_information <- function(cov, idxs = NULL) {
  .Call(r_gaussian_oinfo, as.matrix(cov), idxs)
}

gaussian_description_complexity <- function(cov, idxs = NULL) {
  .Call(r_gaussian_desc, as.matrix(cov), idxs)
}

gaussian_co_information <- function(cov, idxs = NULL) {
  .Call(r_gaussian_coinfo, as.matrix(cov), idxs)
}

gaussian_tse_complexity <- function(cov, num_samples = 100L, seed = 0L) {
  .Call(r_gaussian_tse, as.matrix(cov), as.integer(num_samples), as.integer(seed))
}

gaussian_connected_information <- function(cov, idxs = NULL, maximum_order = NULL) {
  mo <- if (is.null(maximum_order)) NULL else as.integer(maximum_order)
  .Call(r_gaussian_connected_info, as.matrix(cov), idxs, mo)
}

gaussian_ped <- function(data, inputs = NULL, cov = NULL) {
  cm <- if (is.null(cov)) NULL else as.matrix(cov)
  .Call(r_gaussian_ped, as.matrix(data), inputs, cm)
}

gaussian_pid <- function(inputs, target, data = NULL, cov = NULL, redundancy_function = "mmi") {
  dm <- if (is.null(data)) NULL else as.matrix(data)
  cm <- if (is.null(cov)) NULL else as.matrix(cov)
  .Call(
    r_gaussian_pid,
    as.integer(inputs), as.integer(target), dm, cm, as.character(redundancy_function)
  )
}

gaussian_phiid <- function(inputs, target, data = NULL, cov = NULL, redundancy_function = "mmi") {
  dm <- if (is.null(data)) NULL else as.matrix(data)
  cm <- if (is.null(cov)) NULL else as.matrix(cov)
  .Call(
    r_gaussian_phiid,
    as.integer(inputs), as.integer(target), dm, cm, as.character(redundancy_function)
  )
}

gaussian_gid <- function(inputs, data, cov_posterior, cov_prior) {
  .Call(
    r_gaussian_gid,
    as.integer(inputs), as.matrix(data), as.matrix(cov_posterior), as.matrix(cov_prior)
  )
}

gaussian_idep_pid <- function(input_0, input_1, target, cov = NULL, data = NULL) {
  cm <- if (is.null(cov)) NULL else as.matrix(cov)
  dm <- if (is.null(data)) NULL else as.matrix(data)
  .Call(
    r_gaussian_idep_pid,
    as.integer(input_0), as.integer(input_1), as.integer(target), cm, dm
  )
}

gaussian_irreducible_synergy <- function(cov, inputs) {
  .Call(r_gaussian_irreducible_synergy, as.matrix(cov), as.integer(inputs))
}

gaussian_simulated_annealing <- function(
    cov,
    size,
    objective = "neg_o_information",
    temperature = 1.0,
    cooling_rate = 0.99,
    min_temperature = 1e-3,
    iters_per_temperature = 50L,
    convergence_window = 10L,
    convergence_threshold = 1e-6,
    seed = 0L
) {
  .Call(
    r_gaussian_sa,
    as.matrix(cov), as.character(objective), as.integer(size),
    as.numeric(temperature), as.numeric(cooling_rate), as.numeric(min_temperature),
    as.integer(iters_per_temperature), as.integer(convergence_window),
    as.numeric(convergence_threshold), as.integer(seed)
  )
}

gaussian_neg_o_information <- function(cov, idxs = NULL) {
  .Call(r_gaussian_neg_oinfo, as.matrix(cov), idxs)
}

gaussian_local_conditional_entropy <- function(idxs_x, idxs_y, data, cov = NULL) {
  cm <- if (is.null(cov)) NULL else as.matrix(cov)
  .Call(r_gaussian_local_cond_ent, as.integer(idxs_x), as.integer(idxs_y), as.matrix(data), cm)
}

gaussian_local_mutual_information <- function(idxs_x, idxs_y, data, cov = NULL) {
  cm <- if (is.null(cov)) NULL else as.matrix(cov)
  .Call(r_gaussian_local_mi, as.integer(idxs_x), as.integer(idxs_y), as.matrix(data), cm)
}

gaussian_local_conditional_mutual_information <- function(idxs_x, idxs_y, idxs_z, data, cov = NULL) {
  cm <- if (is.null(cov)) NULL else as.matrix(cov)
  .Call(r_gaussian_local_cmi, as.integer(idxs_x), as.integer(idxs_y), as.integer(idxs_z), as.matrix(data), cm)
}

gaussian_local_kl_divergence <- function(cov_posterior, cov_prior, data) {
  .Call(r_gaussian_local_kl, as.matrix(cov_posterior), as.matrix(cov_prior), as.matrix(data))
}

gaussian_local_total_correlation <- function(data, cov = NULL, idxs = NULL) {
  cm <- if (is.null(cov)) NULL else as.matrix(cov)
  .Call(r_gaussian_local_tc, as.matrix(data), cm, idxs)
}

gaussian_local_delta_k <- function(k, data, cov = NULL, idxs = NULL) {
  cm <- if (is.null(cov)) NULL else as.matrix(cov)
  .Call(r_gaussian_local_delta_k, as.integer(k), as.matrix(data), cm, idxs)
}

gaussian_local_s_information <- function(data, cov = NULL, idxs = NULL) {
  cm <- if (is.null(cov)) NULL else as.matrix(cov)
  .Call(r_gaussian_local_sinfo, as.matrix(data), cm, idxs)
}

gaussian_local_dual_total_correlation <- function(data, cov = NULL, idxs = NULL) {
  cm <- if (is.null(cov)) NULL else as.matrix(cov)
  .Call(r_gaussian_local_dtc, as.matrix(data), cm, idxs)
}

gaussian_local_o_information <- function(data, cov = NULL, idxs = NULL) {
  cm <- if (is.null(cov)) NULL else as.matrix(cov)
  .Call(r_gaussian_local_oinfo, as.matrix(data), cm, idxs)
}

gaussian_local_description_complexity <- function(data, cov = NULL, idxs = NULL) {
  cm <- if (is.null(cov)) NULL else as.matrix(cov)
  .Call(r_gaussian_local_desc, as.matrix(data), cm, idxs)
}

gaussian_local_co_information <- function(data, cov = NULL, idxs = NULL) {
  cm <- if (is.null(cov)) NULL else as.matrix(cov)
  .Call(r_gaussian_local_coinfo, as.matrix(data), cm, idxs)
}

gaussian_representational_complexity <- function(avg, comparator = "min") {
  .nthwise_rep_complexity(avg, comparator)
}

gaussian_alpha_synergistic_entropy <- function(data, alpha, cov = NULL, idxs = NULL, num_samples = NULL, definition = "min", seed = 0L) {
  cm <- if (is.null(cov)) NULL else as.matrix(cov)
  ns <- if (is.null(num_samples)) NULL else as.integer(num_samples)
  .Call(r_gaussian_alpha_synergistic_entropy, as.matrix(data), as.integer(alpha), cm, idxs, ns, as.character(definition), as.integer(seed))
}

gaussian_partial_entropy_spectra <- function(data, cov = NULL, idxs = NULL, num_samples = NULL, definition = "min", seed = 0L) {
  cm <- if (is.null(cov)) NULL else as.matrix(cov)
  ns <- if (is.null(num_samples)) NULL else as.integer(num_samples)
  .Call(r_gaussian_partial_entropy_spectra, as.matrix(data), cm, idxs, ns, as.character(definition), as.integer(seed))
}

gaussian_partial_kl_spectra <- function(data, cov_posterior, cov_prior, idxs = NULL, num_samples = NULL, definition = "min", seed = 0L) {
  ns <- if (is.null(num_samples)) NULL else as.integer(num_samples)
  .Call(r_gaussian_partial_kl_spectra, as.matrix(data), as.matrix(cov_posterior), as.matrix(cov_prior), idxs, ns, as.character(definition), as.integer(seed))
}

gaussian_partial_tc_spectra <- function(data, cov = NULL, idxs = NULL, num_samples = NULL, definition = "min", seed = 0L) {
  cm <- if (is.null(cov)) NULL else as.matrix(cov)
  ns <- if (is.null(num_samples)) NULL else as.integer(num_samples)
  .Call(r_gaussian_partial_tc_spectra, as.matrix(data), cm, idxs, ns, as.character(definition), as.integer(seed))
}

gaussian_partial_info_spectra <- function(inputs, target, data, cov = NULL, num_samples = NULL, definition = "min", seed = 0L) {
  cm <- if (is.null(cov)) NULL else as.matrix(cov)
  ns <- if (is.null(num_samples)) NULL else as.integer(num_samples)
  .Call(r_gaussian_partial_info_spectra, as.integer(inputs), as.integer(target), as.matrix(data), cm, ns, as.character(definition), as.integer(seed))
}

gaussian_fftfreqs_hz <- function(nperseg, fs) {
  .Call(r_gaussian_fftfreqs_hz, as.integer(nperseg), as.numeric(fs))
}

gaussian_construct_csd_tensor <- function(idxs, data, fs = 1.0, nperseg = 256L) {
  res <- .Call(r_gaussian_construct_csd_tensor, as.integer(idxs), as.matrix(data), as.numeric(fs), as.integer(nperseg))
  csd <- array(complex(real = as.numeric(res$csd_real), imaginary = as.numeric(res$csd_imag)), dim = dim(res$csd_real))
  list(csd = csd, omega = res$omega)
}

gaussian_differential_entropy_rate <- function(idxs, data, fs = 1.0, nperseg = 256L) {
  .Call(r_gaussian_diff_ent_rate, as.integer(idxs), as.matrix(data), as.numeric(fs), as.integer(nperseg))
}

gaussian_mutual_information_rate <- function(idxs_x, idxs_y, data, fs = 1.0, nperseg = 256L) {
  .Call(r_gaussian_mi_rate, as.integer(idxs_x), as.integer(idxs_y), as.matrix(data), as.numeric(fs), as.integer(nperseg))
}

gaussian_total_correlation_rate <- function(idxs, data, fs = 1.0, nperseg = 256L) {
  .Call(r_gaussian_tc_rate, as.integer(idxs), as.matrix(data), as.numeric(fs), as.integer(nperseg))
}

gaussian_k_wms_rate <- function(idxs, k, data, fs = 1.0, nperseg = 256L) {
  .Call(r_gaussian_k_wms_rate, as.integer(idxs), as.integer(k), as.matrix(data), as.numeric(fs), as.integer(nperseg))
}

gaussian_dual_total_correlation_rate <- function(idxs, data, fs = 1.0, nperseg = 256L) {
  .Call(r_gaussian_dtc_rate, as.integer(idxs), as.matrix(data), as.numeric(fs), as.integer(nperseg))
}

gaussian_s_information_rate <- function(idxs, data, fs = 1.0, nperseg = 256L) {
  .Call(r_gaussian_sinfo_rate, as.integer(idxs), as.matrix(data), as.numeric(fs), as.integer(nperseg))
}

gaussian_o_information_rate <- function(idxs, data, fs = 1.0, nperseg = 256L) {
  .Call(r_gaussian_oinfo_rate, as.integer(idxs), as.matrix(data), as.numeric(fs), as.integer(nperseg))
}

gaussian_maxent_covariance <- function(cov, marginal_constraints = NULL, order = NULL, max_iters = 1000L, tol = 1e-8) {
  ord <- if (is.null(order)) NULL else as.integer(order)
  .Call(r_gaussian_maxent_cov, as.matrix(cov), marginal_constraints, ord, as.integer(max_iters), as.numeric(tol))
}

gaussian_information_decay <- function(data, lags = 1:16, target_idxs = NULL, source_idxs = NULL, mode = "node_to_system") {
  impact_gaussian_decay(data, lags = lags, target_idxs = target_idxs, source_idxs = source_idxs, mode = mode)
}

gaussian_information_impact <- function(data, lags = 1:16, target_idxs = NULL, source_idxs = NULL, mode = "node_to_system", model = "double_exp", horizon = "infinite") {
  impact_gaussian(data, lags = lags, target_idxs = target_idxs, source_idxs = source_idxs, mode = mode, model = model, horizon = horizon)
}

gaussian_asymptotic_information <- function(data, lags = 1:16, target_idxs = NULL, source_idxs = NULL, mode = "node_to_system", model = "double_exp") {
  .Call(
    r_impact_gaussian_asymptotic,
    as.matrix(data), as.integer(lags), target_idxs, source_idxs,
    as.character(mode), as.character(model)
  )
}

# =========================================================================
# KNN
# =========================================================================

knn_differential_entropy <- function(data, k = 3L, idxs = NULL, p = Inf, noise_level = 0.0, seed = 0L) {
  .Call(
    r_knn_diff_ent,
    as.matrix(data), as.integer(k), idxs, as.numeric(p), as.numeric(noise_level), as.integer(seed)
  )
}

knn_conditional_entropy <- function(idxs_x, idxs_y, data, k = 3L, p = Inf) {
  .Call(
    r_knn_cond_ent,
    as.integer(idxs_x), as.integer(idxs_y), as.matrix(data), as.integer(k), as.numeric(p)
  )
}

knn_mutual_information <- function(idxs_x, idxs_y, data, k = 3L, algorithm = 1L, p = Inf) {
  .Call(
    r_knn_mi,
    as.integer(idxs_x), as.integer(idxs_y), as.matrix(data),
    as.integer(k), as.integer(algorithm), as.numeric(p)
  )
}

knn_conditional_mutual_information <- function(idxs_x, idxs_y, idxs_z, data, k = 3L, p = Inf) {
  .Call(
    r_knn_cmi,
    as.integer(idxs_x), as.integer(idxs_y), as.integer(idxs_z),
    as.matrix(data), as.integer(k), as.numeric(p)
  )
}

knn_kl_divergence <- function(posterior_data, prior_data, k = 3L, p = Inf) {
  .Call(r_knn_kl, as.matrix(posterior_data), as.matrix(prior_data), as.integer(k), as.numeric(p))
}

knn_total_correlation <- function(data, k = 3L, idxs = NULL, algorithm = 1L) {
  .Call(r_knn_tc, as.matrix(data), as.integer(k), idxs, as.integer(algorithm))
}

knn_dual_total_correlation <- function(data, k = 3L, idxs = NULL) {
  .Call(r_knn_dtc, as.matrix(data), as.integer(k), idxs)
}

knn_s_information <- function(data, k = 3L, idxs = NULL) {
  .Call(r_knn_sinfo, as.matrix(data), as.integer(k), idxs)
}

knn_o_information <- function(data, k = 3L, idxs = NULL) {
  .Call(r_knn_oinfo, as.matrix(data), as.integer(k), idxs)
}

knn_description_complexity <- function(data, k = 3L, idxs = NULL) {
  .Call(r_knn_desc, as.matrix(data), as.integer(k), idxs)
}

knn_co_information <- function(data, k = 3L, idxs = NULL, p = Inf) {
  .Call(r_knn_coinfo, as.matrix(data), as.integer(k), idxs, as.numeric(p))
}

knn_ped <- function(data, k = 3L, inputs = NULL, p = Inf) {
  .Call(r_knn_ped, as.matrix(data), as.integer(k), inputs, as.numeric(p))
}

knn_pid <- function(inputs, target, data, k = 3L, redundancy_function = "mmi", algorithm = 1L, p = Inf) {
  .Call(
    r_knn_pid,
    as.integer(inputs), as.integer(target), as.matrix(data),
    as.integer(k), as.character(redundancy_function), as.integer(algorithm), as.numeric(p)
  )
}

knn_phiid <- function(inputs, target, data, k = 3L, redundancy_function = "mmi", algorithm = 1L, p = Inf) {
  .Call(
    r_knn_phiid,
    as.integer(inputs), as.integer(target), as.matrix(data),
    as.integer(k), as.character(redundancy_function), as.integer(algorithm), as.numeric(p)
  )
}

knn_idep_pid <- function(input_0, input_1, target, data, k = 3L, algorithm = 1L, p = Inf, n_bins = NULL, seed = 0L) {
  nb <- if (is.null(n_bins)) NULL else as.integer(n_bins)
  .Call(
    r_knn_idep_pid,
    as.integer(input_0), as.integer(input_1), as.integer(target), as.matrix(data),
    as.integer(k), as.integer(algorithm), as.numeric(p), nb, as.integer(seed)
  )
}

knn_sample_entropy <- function(idx, data, m = 2L, r = 0.2, normalize_r = TRUE, norm = Inf) {
  .Call(
    r_knn_sample_entropy,
    as.integer(idx), as.matrix(data), as.integer(m), as.numeric(r),
    as.logical(normalize_r), as.numeric(norm)
  )
}

knn_cross_sample_entropy <- function(idx_x, idx_y, data, m = 2L, r = 0.2, norm = Inf) {
  .Call(
    r_knn_cross_sample_entropy,
    as.integer(idx_x), as.integer(idx_y), as.matrix(data),
    as.integer(m), as.numeric(r), as.numeric(norm)
  )
}

knn_mutual_information_1 <- function(idxs_x, idxs_y, data, k = 3L, p = Inf) {
  knn_mutual_information(idxs_x, idxs_y, data, k = k, algorithm = 1L, p = p)
}

knn_mutual_information_2 <- function(idxs_x, idxs_y, data, k = 3L, p = Inf) {
  knn_mutual_information(idxs_x, idxs_y, data, k = k, algorithm = 2L, p = p)
}

knn_total_correlation_1 <- function(data, k = 3L, idxs = NULL) {
  knn_total_correlation(data, k = k, idxs = idxs, algorithm = 1L)
}

knn_total_correlation_2 <- function(data, k = 3L, idxs = NULL) {
  knn_total_correlation(data, k = k, idxs = idxs, algorithm = 2L)
}

knn_tse_complexity <- function(data, k = 3L, num_samples = 100L, idxs = NULL, algorithm = 1L, seed = 0L) {
  .Call(r_knn_tse, as.matrix(data), as.integer(k), as.integer(num_samples), idxs, as.integer(algorithm), as.integer(seed))
}

knn_connected_information <- function(data, k = 3L, idxs = NULL, maximum_order = NULL, n_bins = NULL) {
  mo <- if (is.null(maximum_order)) NULL else as.integer(maximum_order)
  nb <- if (is.null(n_bins)) NULL else as.integer(n_bins)
  .Call(r_knn_connected_info, as.matrix(data), as.integer(k), idxs, mo, nb)
}

knn_local_precompute_sources <- function(data, k = 5L, p = Inf) {
  .Call(r_knn_local_precompute_sources, as.matrix(data), as.integer(k), as.numeric(p))
}

knn_gid <- function(inputs, posterior_data, prior_data, k = 3L, p = Inf) {
  .Call(r_knn_gid, as.integer(inputs), as.matrix(posterior_data), as.matrix(prior_data), as.integer(k), as.numeric(p))
}

knn_representational_complexity <- function(avg, comparator = "min") {
  .nthwise_rep_complexity(avg, comparator)
}

knn_alpha_synergistic_entropy <- function(data, alpha, k = 3L, idxs = NULL, num_samples = NULL, definition = "min", p = Inf, seed = 0L) {
  ns <- if (is.null(num_samples)) NULL else as.integer(num_samples)
  .Call(r_knn_alpha_synergistic_entropy, as.matrix(data), as.integer(alpha), as.integer(k), idxs, ns, as.character(definition), as.numeric(p), as.integer(seed))
}

knn_partial_entropy_spectra <- function(data, k = 3L, idxs = NULL, num_samples = NULL, definition = "min", p = Inf, seed = 0L) {
  ns <- if (is.null(num_samples)) NULL else as.integer(num_samples)
  .Call(r_knn_partial_entropy_spectra, as.matrix(data), as.integer(k), idxs, ns, as.character(definition), as.numeric(p), as.integer(seed))
}

knn_partial_kl_spectra <- function(posterior_data, prior_data, k = 3L, idxs = NULL, num_samples = NULL, definition = "min", p = Inf, seed = 0L) {
  ns <- if (is.null(num_samples)) NULL else as.integer(num_samples)
  .Call(r_knn_partial_kl_spectra, as.matrix(posterior_data), as.matrix(prior_data), as.integer(k), idxs, ns, as.character(definition), as.numeric(p), as.integer(seed))
}

knn_partial_tc_spectra <- function(data, k = 3L, idxs = NULL, num_samples = NULL, definition = "min", p = Inf, seed = 0L) {
  ns <- if (is.null(num_samples)) NULL else as.integer(num_samples)
  .Call(r_knn_partial_tc_spectra, as.matrix(data), as.integer(k), idxs, ns, as.character(definition), as.numeric(p), as.integer(seed))
}

knn_partial_info_spectra <- function(inputs, target, data, k = 3L, num_samples = NULL, definition = "min", p = Inf, seed = 0L) {
  ns <- if (is.null(num_samples)) NULL else as.integer(num_samples)
  .Call(r_knn_partial_info_spectra, as.integer(inputs), as.integer(target), as.matrix(data), as.integer(k), ns, as.character(definition), as.numeric(p), as.integer(seed))
}

knn_differential_entropy_rate <- function(idxs, data, k = 3L, lag = 1L, p = Inf) {
  .Call(r_knn_diff_ent_rate, as.integer(idxs), as.matrix(data), as.integer(k), as.integer(lag), as.numeric(p))
}

knn_mutual_information_rate <- function(idxs_x, idxs_y, data, k = 3L, lag = 1L, p = Inf) {
  .Call(r_knn_mi_rate, as.integer(idxs_x), as.integer(idxs_y), as.matrix(data), as.integer(k), as.integer(lag), as.numeric(p))
}

knn_total_correlation_rate <- function(idxs, data, k = 3L, lag = 1L, p = Inf) {
  .Call(r_knn_tc_rate, as.integer(idxs), as.matrix(data), as.integer(k), as.integer(lag), as.numeric(p))
}

knn_dual_total_correlation_rate <- function(idxs, data, k = 3L, lag = 1L, p = Inf) {
  .Call(r_knn_dtc_rate, as.integer(idxs), as.matrix(data), as.integer(k), as.integer(lag), as.numeric(p))
}

knn_s_information_rate <- function(idxs, data, k = 3L, lag = 1L, p = Inf) {
  .Call(r_knn_sinfo_rate, as.integer(idxs), as.matrix(data), as.integer(k), as.integer(lag), as.numeric(p))
}

knn_o_information_rate <- function(idxs, data, k = 3L, lag = 1L, p = Inf) {
  .Call(r_knn_oinfo_rate, as.integer(idxs), as.matrix(data), as.integer(k), as.integer(lag), as.numeric(p))
}

knn_information_decay <- function(data, lags = 1:16, k = 5L, target_idxs = NULL, source_idxs = NULL, mode = "node_to_system", algorithm = 1L, p = Inf) {
  .Call(r_impact_knn_decay, as.matrix(data), as.integer(lags), as.integer(k), target_idxs, source_idxs, as.character(mode), as.integer(algorithm), as.numeric(p))
}

knn_information_impact <- function(data, lags = 1:16, k = 5L, target_idxs = NULL, source_idxs = NULL, mode = "node_to_system", model = "double_exp", horizon = "infinite", algorithm = 1L, p = Inf) {
  .Call(r_impact_knn, as.matrix(data), as.integer(lags), as.integer(k), target_idxs, source_idxs, as.character(mode), as.character(model), as.character(horizon), as.integer(algorithm), as.numeric(p))
}

knn_asymptotic_information <- function(data, lags = 1:16, k = 5L, target_idxs = NULL, source_idxs = NULL, mode = "node_to_system", model = "double_exp", algorithm = 1L, p = Inf) {
  .Call(r_impact_knn_asymptotic, as.matrix(data), as.integer(lags), as.integer(k), target_idxs, source_idxs, as.character(mode), as.character(model), as.integer(algorithm), as.numeric(p))
}

# =========================================================================
# Neural
# =========================================================================

neural_flow_new <- function(dim, dim_context = 0L, num_layers = 3L, hidden_features = 32L, seed = 0L) {
  .Call(
    r_neural_flow_new,
    as.integer(dim), as.integer(dim_context), as.integer(num_layers),
    as.integer(hidden_features), as.integer(seed)
  )
}

neural_flow_fit <- function(flow, data, context = NULL, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  cm <- if (is.null(context)) NULL else as.matrix(context)
  invisible(.Call(
    r_neural_flow_fit,
    flow, as.matrix(data), cm, as.integer(batch_size),
    as.numeric(lr), as.integer(num_epochs), as.integer(seed)
  ))
}

neural_flow_log_prob <- function(flow, data, context = NULL) {
  cm <- if (is.null(context)) NULL else as.matrix(context)
  .Call(r_neural_flow_log_prob, flow, as.matrix(data), cm)
}

neural_flow_evaluate <- function(flow, data, context = NULL) {
  cm <- if (is.null(context)) NULL else as.matrix(context)
  .Call(r_neural_flow_evaluate, flow, as.matrix(data), cm)
}

neural_flow_sample <- function(flow, n_samples, context = NULL, seed = 0L) {
  cm <- if (is.null(context)) NULL else as.matrix(context)
  .Call(r_neural_flow_sample, flow, as.integer(n_samples), cm, as.integer(seed))
}

neural_differential_entropy <- function(idxs, data, num_layers = 3L, hidden_features = 32L, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  .Call(
    r_neural_diff_ent,
    as.integer(idxs), as.matrix(data), as.integer(num_layers), as.integer(hidden_features),
    as.integer(batch_size), as.numeric(lr), as.integer(num_epochs), as.integer(seed)
  )
}

neural_mutual_information <- function(idxs_x, idxs_y, data, num_layers = 3L, hidden_features = 32L, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  .Call(
    r_neural_mi,
    as.integer(idxs_x), as.integer(idxs_y), as.matrix(data),
    as.integer(num_layers), as.integer(hidden_features),
    as.integer(batch_size), as.numeric(lr), as.integer(num_epochs), as.integer(seed)
  )
}

neural_total_correlation <- function(idxs, data, num_layers = 3L, hidden_features = 32L, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  .Call(
    r_neural_tc,
    as.integer(idxs), as.matrix(data), as.integer(num_layers), as.integer(hidden_features),
    as.integer(batch_size), as.numeric(lr), as.integer(num_epochs), as.integer(seed)
  )
}

neural_o_information <- function(idxs, data, num_layers = 3L, hidden_features = 32L, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  .Call(
    r_neural_oinfo,
    as.integer(idxs), as.matrix(data), as.integer(num_layers), as.integer(hidden_features),
    as.integer(batch_size), as.numeric(lr), as.integer(num_epochs), as.integer(seed)
  )
}

neural_pid <- function(inputs, target, data, redundancy_function = "mmi", num_layers = 3L, hidden_features = 32L, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  .Call(
    r_neural_pid,
    as.integer(inputs), as.integer(target), as.matrix(data), as.character(redundancy_function),
    as.integer(num_layers), as.integer(hidden_features),
    as.integer(batch_size), as.numeric(lr), as.integer(num_epochs), as.integer(seed)
  )
}

neural_conditional_entropy <- function(idxs_x, idxs_y, data, num_layers = 3L, hidden_features = 32L, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  cfg <- .nthwise_neural_cfg(num_layers, hidden_features, batch_size, lr, num_epochs, seed)
  .Call(r_neural_cond_ent, as.integer(idxs_x), as.integer(idxs_y), as.matrix(data), cfg)
}

neural_conditional_mutual_information <- function(idxs_x, idxs_y, idxs_z, data, num_layers = 3L, hidden_features = 32L, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  cfg <- .nthwise_neural_cfg(num_layers, hidden_features, batch_size, lr, num_epochs, seed)
  .Call(r_neural_cmi, as.integer(idxs_x), as.integer(idxs_y), as.integer(idxs_z), as.matrix(data), cfg)
}

neural_kl_divergence <- function(flow_posterior, flow_prior, n_samples = 1000L, seed = 0L) {
  .Call(r_neural_kl, flow_posterior, flow_prior, as.integer(n_samples), as.integer(seed))
}

neural_dual_total_correlation <- function(idxs, data, num_layers = 3L, hidden_features = 32L, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  cfg <- .nthwise_neural_cfg(num_layers, hidden_features, batch_size, lr, num_epochs, seed)
  .Call(r_neural_dtc, as.integer(idxs), as.matrix(data), cfg)
}

neural_s_information <- function(idxs, data, num_layers = 3L, hidden_features = 32L, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  cfg <- .nthwise_neural_cfg(num_layers, hidden_features, batch_size, lr, num_epochs, seed)
  .Call(r_neural_sinfo, as.integer(idxs), as.matrix(data), cfg)
}

neural_higher_order_information <- function(idxs, data, num_layers = 3L, hidden_features = 32L, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  cfg <- .nthwise_neural_cfg(num_layers, hidden_features, batch_size, lr, num_epochs, seed)
  .Call(r_neural_higher_order, as.integer(idxs), as.matrix(data), cfg)
}

neural_description_complexity <- function(idxs, data, num_layers = 3L, hidden_features = 32L, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  cfg <- .nthwise_neural_cfg(num_layers, hidden_features, batch_size, lr, num_epochs, seed)
  .Call(r_neural_desc, as.integer(idxs), as.matrix(data), cfg)
}

neural_co_information <- function(idxs, data, num_layers = 3L, hidden_features = 32L, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  cfg <- .nthwise_neural_cfg(num_layers, hidden_features, batch_size, lr, num_epochs, seed)
  .Call(r_neural_coinfo, as.integer(idxs), as.matrix(data), cfg)
}

neural_tse_complexity <- function(idxs, data, num_samples = 100L, num_layers = 3L, hidden_features = 32L, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  cfg <- .nthwise_neural_cfg(num_layers, hidden_features, batch_size, lr, num_epochs, seed)
  .Call(r_neural_tse, as.integer(idxs), as.matrix(data), as.integer(num_samples), cfg, as.integer(seed))
}

neural_connected_information <- function(idxs, data, maximum_order = NULL, n_flow_samples = 5000L, n_bins = NULL, num_layers = 3L, hidden_features = 32L, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  mo <- if (is.null(maximum_order)) NULL else as.integer(maximum_order)
  nb <- if (is.null(n_bins)) NULL else as.integer(n_bins)
  cfg <- .nthwise_neural_cfg(num_layers, hidden_features, batch_size, lr, num_epochs, seed)
  .Call(r_neural_connected_info, as.integer(idxs), as.matrix(data), mo, as.integer(n_flow_samples), nb, cfg, as.integer(seed))
}

neural_ped <- function(data, inputs = NULL, num_layers = 3L, hidden_features = 32L, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  cfg <- .nthwise_neural_cfg(num_layers, hidden_features, batch_size, lr, num_epochs, seed)
  .Call(r_neural_ped, as.matrix(data), inputs, cfg)
}

neural_phiid <- function(inputs, target, data, redundancy_function = "mmi", num_layers = 3L, hidden_features = 32L, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  cfg <- .nthwise_neural_cfg(num_layers, hidden_features, batch_size, lr, num_epochs, seed)
  .Call(r_neural_phiid, as.integer(inputs), as.integer(target), as.matrix(data), as.character(redundancy_function), cfg)
}

neural_gid <- function(inputs, data_posterior, data_prior, num_layers = 3L, hidden_features = 32L, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  cfg <- .nthwise_neural_cfg(num_layers, hidden_features, batch_size, lr, num_epochs, seed)
  .Call(r_neural_gid, as.integer(inputs), as.matrix(data_posterior), as.matrix(data_prior), cfg)
}

neural_representational_complexity <- function(avg, comparator = "min") {
  .nthwise_rep_complexity(avg, comparator)
}

neural_idep_pid <- function(input_0, input_1, target, data, n_bins = NULL, num_layers = 3L, hidden_features = 32L, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  nb <- if (is.null(n_bins)) NULL else as.integer(n_bins)
  cfg <- .nthwise_neural_cfg(num_layers, hidden_features, batch_size, lr, num_epochs, seed)
  .Call(r_neural_idep_pid, as.integer(input_0), as.integer(input_1), as.integer(target), as.matrix(data), nb, cfg, as.integer(seed))
}

neural_alpha_synergistic_entropy <- function(idxs, data, alpha, num_samples = NULL, definition = "min", num_layers = 3L, hidden_features = 32L, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  ns <- if (is.null(num_samples)) NULL else as.integer(num_samples)
  cfg <- .nthwise_neural_cfg(num_layers, hidden_features, batch_size, lr, num_epochs, seed)
  .Call(r_neural_alpha_synergistic_entropy, as.integer(idxs), as.matrix(data), as.integer(alpha), ns, as.character(definition), cfg, as.integer(seed))
}

neural_partial_entropy_spectra <- function(idxs, data, num_samples = NULL, definition = "min", num_layers = 3L, hidden_features = 32L, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  ns <- if (is.null(num_samples)) NULL else as.integer(num_samples)
  cfg <- .nthwise_neural_cfg(num_layers, hidden_features, batch_size, lr, num_epochs, seed)
  .Call(r_neural_partial_entropy_spectra, as.integer(idxs), as.matrix(data), ns, as.character(definition), cfg, as.integer(seed))
}

neural_partial_kl_spectra <- function(idxs, data_posterior, data_prior, num_samples = NULL, definition = "min", num_layers = 3L, hidden_features = 32L, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  ns <- if (is.null(num_samples)) NULL else as.integer(num_samples)
  cfg <- .nthwise_neural_cfg(num_layers, hidden_features, batch_size, lr, num_epochs, seed)
  .Call(r_neural_partial_kl_spectra, as.integer(idxs), as.matrix(data_posterior), as.matrix(data_prior), ns, as.character(definition), cfg, as.integer(seed))
}

neural_partial_tc_spectra <- function(idxs, data, num_samples = NULL, definition = "min", num_layers = 3L, hidden_features = 32L, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  ns <- if (is.null(num_samples)) NULL else as.integer(num_samples)
  cfg <- .nthwise_neural_cfg(num_layers, hidden_features, batch_size, lr, num_epochs, seed)
  .Call(r_neural_partial_tc_spectra, as.integer(idxs), as.matrix(data), ns, as.character(definition), cfg, as.integer(seed))
}

neural_partial_info_spectra <- function(inputs, target, data, num_samples = NULL, definition = "min", num_layers = 3L, hidden_features = 32L, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  ns <- if (is.null(num_samples)) NULL else as.integer(num_samples)
  cfg <- .nthwise_neural_cfg(num_layers, hidden_features, batch_size, lr, num_epochs, seed)
  .Call(r_neural_partial_info_spectra, as.integer(inputs), as.integer(target), as.matrix(data), ns, as.character(definition), cfg, as.integer(seed))
}

neural_differential_entropy_rate <- function(idxs, data, lag = 1L, num_layers = 3L, hidden_features = 32L, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  cfg <- .nthwise_neural_cfg(num_layers, hidden_features, batch_size, lr, num_epochs, seed)
  .Call(r_neural_diff_ent_rate, as.integer(idxs), as.matrix(data), as.integer(lag), cfg)
}

neural_mutual_information_rate <- function(idxs_x, idxs_y, data, lag = 1L, num_layers = 3L, hidden_features = 32L, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  cfg <- .nthwise_neural_cfg(num_layers, hidden_features, batch_size, lr, num_epochs, seed)
  .Call(r_neural_mi_rate, as.integer(idxs_x), as.integer(idxs_y), as.matrix(data), as.integer(lag), cfg)
}

neural_total_correlation_rate <- function(idxs, data, lag = 1L, num_layers = 3L, hidden_features = 32L, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  cfg <- .nthwise_neural_cfg(num_layers, hidden_features, batch_size, lr, num_epochs, seed)
  .Call(r_neural_tc_rate, as.integer(idxs), as.matrix(data), as.integer(lag), cfg)
}

neural_dual_total_correlation_rate <- function(idxs, data, lag = 1L, num_layers = 3L, hidden_features = 32L, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  cfg <- .nthwise_neural_cfg(num_layers, hidden_features, batch_size, lr, num_epochs, seed)
  .Call(r_neural_dtc_rate, as.integer(idxs), as.matrix(data), as.integer(lag), cfg)
}

neural_s_information_rate <- function(idxs, data, lag = 1L, num_layers = 3L, hidden_features = 32L, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  cfg <- .nthwise_neural_cfg(num_layers, hidden_features, batch_size, lr, num_epochs, seed)
  .Call(r_neural_sinfo_rate, as.integer(idxs), as.matrix(data), as.integer(lag), cfg)
}

neural_o_information_rate <- function(idxs, data, lag = 1L, num_layers = 3L, hidden_features = 32L, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  cfg <- .nthwise_neural_cfg(num_layers, hidden_features, batch_size, lr, num_epochs, seed)
  .Call(r_neural_oinfo_rate, as.integer(idxs), as.matrix(data), as.integer(lag), cfg)
}

neural_information_decay <- function(data, lags = 1:16, target_idxs = NULL, source_idxs = NULL, mode = "node_to_system", num_layers = 3L, hidden_features = 32L, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  cfg <- .nthwise_neural_cfg(num_layers, hidden_features, batch_size, lr, num_epochs, seed)
  .Call(r_impact_neural_decay, as.matrix(data), as.integer(lags), target_idxs, source_idxs, as.character(mode), cfg)
}

neural_information_impact <- function(data, lags = 1:16, target_idxs = NULL, source_idxs = NULL, mode = "node_to_system", model = "double_exp", horizon = "infinite", num_layers = 3L, hidden_features = 32L, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  cfg <- .nthwise_neural_cfg(num_layers, hidden_features, batch_size, lr, num_epochs, seed)
  .Call(r_impact_neural, as.matrix(data), as.integer(lags), target_idxs, source_idxs, as.character(mode), as.character(model), as.character(horizon), cfg)
}

neural_asymptotic_information <- function(data, lags = 1:16, target_idxs = NULL, source_idxs = NULL, mode = "node_to_system", model = "double_exp", num_layers = 3L, hidden_features = 32L, batch_size = 256L, lr = 5e-3, num_epochs = 60L, seed = 0L) {
  cfg <- .nthwise_neural_cfg(num_layers, hidden_features, batch_size, lr, num_epochs, seed)
  .Call(r_impact_neural_asymptotic, as.matrix(data), as.integer(lags), target_idxs, source_idxs, as.character(mode), as.character(model), cfg)
}

# =========================================================================
# Mixed
# =========================================================================

mixed_shannon_entropy <- function(discrete_vars, continuous_vars, continuous_estimator = "gaussian", k = 3L) {
  .Call(
    r_mixed_shannon_entropy,
    as.matrix(discrete_vars), as.matrix(continuous_vars),
    as.character(continuous_estimator), as.integer(k)
  )
}

mixed_conditional_entropy <- function(discrete_vars, continuous_vars, conditional = "discrete", continuous_estimator = "gaussian", k = 3L) {
  .Call(
    r_mixed_cond_ent,
    as.matrix(discrete_vars), as.matrix(continuous_vars),
    as.character(conditional), as.character(continuous_estimator), as.integer(k)
  )
}

mixed_mutual_information <- function(discrete_vars, continuous_vars, continuous_estimator = "gaussian", k = 3L) {
  .Call(
    r_mixed_mi,
    as.matrix(discrete_vars), as.matrix(continuous_vars),
    as.character(continuous_estimator), as.integer(k)
  )
}

mixed_conditional_mutual_information <- function(idxs_x, idxs_y, idxs_z, discrete_vars, continuous_vars, continuous_estimator = "gaussian", k = 3L) {
  .Call(
    r_mixed_cmi,
    as.integer(idxs_x), as.integer(idxs_y), as.integer(idxs_z),
    as.matrix(discrete_vars), as.matrix(continuous_vars),
    as.character(continuous_estimator), as.integer(k)
  )
}

mixed_total_correlation <- function(discrete_vars, continuous_vars, idxs = NULL, continuous_estimator = "gaussian", k = 3L) {
  .Call(
    r_mixed_tc,
    as.matrix(discrete_vars), as.matrix(continuous_vars), idxs,
    as.character(continuous_estimator), as.integer(k)
  )
}

mixed_dual_total_correlation <- function(discrete_vars, continuous_vars, idxs = NULL, continuous_estimator = "gaussian", k = 3L) {
  .Call(
    r_mixed_dtc,
    as.matrix(discrete_vars), as.matrix(continuous_vars), idxs,
    as.character(continuous_estimator), as.integer(k)
  )
}

mixed_s_information <- function(discrete_vars, continuous_vars, idxs = NULL, continuous_estimator = "gaussian", k = 3L) {
  .Call(
    r_mixed_sinfo,
    as.matrix(discrete_vars), as.matrix(continuous_vars), idxs,
    as.character(continuous_estimator), as.integer(k)
  )
}

mixed_o_information <- function(discrete_vars, continuous_vars, idxs = NULL, continuous_estimator = "gaussian", k = 3L) {
  .Call(
    r_mixed_oinfo,
    as.matrix(discrete_vars), as.matrix(continuous_vars), idxs,
    as.character(continuous_estimator), as.integer(k)
  )
}

mixed_pid <- function(inputs, target, discrete_vars, continuous_vars, redundancy_function = "mmi", continuous_estimator = "gaussian", k = 3L) {
  .Call(
    r_mixed_pid,
    as.integer(inputs), as.integer(target), as.matrix(discrete_vars), as.matrix(continuous_vars),
    as.character(redundancy_function), as.character(continuous_estimator), as.integer(k)
  )
}

mixed_idep_pid <- function(input_0, input_1, target, discrete_vars, continuous_vars, continuous_estimator = "gaussian", k = 3L, n_bins = NULL, seed = 0L) {
  nb <- if (is.null(n_bins)) NULL else as.integer(n_bins)
  .Call(
    r_mixed_idep_pid,
    as.integer(input_0), as.integer(input_1), as.integer(target),
    as.matrix(discrete_vars), as.matrix(continuous_vars),
    as.character(continuous_estimator), as.integer(k), nb, as.integer(seed)
  )
}

mixed_kl_divergence <- function(discrete_posterior, continuous_posterior, discrete_prior, continuous_prior, continuous_estimator = "gaussian", k = 3L) {
  .Call(r_mixed_kl, as.matrix(discrete_posterior), as.matrix(continuous_posterior), as.matrix(discrete_prior), as.matrix(continuous_prior), as.character(continuous_estimator), as.integer(k))
}

mixed_description_complexity <- function(discrete_vars, continuous_vars, idxs = NULL, continuous_estimator = "gaussian", k = 3L) {
  .Call(r_mixed_desc, as.matrix(discrete_vars), as.matrix(continuous_vars), idxs, as.character(continuous_estimator), as.integer(k))
}

mixed_co_information <- function(discrete_vars, continuous_vars, idxs = NULL, continuous_estimator = "gaussian", k = 3L) {
  .Call(r_mixed_coinfo, as.matrix(discrete_vars), as.matrix(continuous_vars), idxs, as.character(continuous_estimator), as.integer(k))
}

mixed_tse_complexity <- function(discrete_vars, continuous_vars, num_samples = 100L, idxs = NULL, continuous_estimator = "gaussian", k = 3L, seed = 0L) {
  .Call(r_mixed_tse, as.matrix(discrete_vars), as.matrix(continuous_vars), as.integer(num_samples), idxs, as.character(continuous_estimator), as.integer(k), as.integer(seed))
}

mixed_connected_information <- function(discrete_vars, continuous_vars, idxs = NULL, maximum_order = NULL, continuous_estimator = "gaussian", k = 3L, n_bins = NULL) {
  mo <- if (is.null(maximum_order)) NULL else as.integer(maximum_order)
  nb <- if (is.null(n_bins)) NULL else as.integer(n_bins)
  .Call(r_mixed_connected_info, as.matrix(discrete_vars), as.matrix(continuous_vars), idxs, mo, as.character(continuous_estimator), as.integer(k), nb)
}

mixed_ped <- function(discrete_vars, continuous_vars, inputs = NULL, continuous_estimator = "gaussian", k = 3L) {
  .Call(r_mixed_ped, as.matrix(discrete_vars), as.matrix(continuous_vars), inputs, as.character(continuous_estimator), as.integer(k))
}

mixed_phiid <- function(inputs, target, discrete_vars, continuous_vars, redundancy_function = "mmi", continuous_estimator = "gaussian", k = 3L) {
  .Call(r_mixed_phiid, as.integer(inputs), as.integer(target), as.matrix(discrete_vars), as.matrix(continuous_vars), as.character(redundancy_function), as.character(continuous_estimator), as.integer(k))
}

mixed_gid <- function(inputs, discrete_posterior, continuous_posterior, discrete_prior, continuous_prior, continuous_estimator = "gaussian", k = 3L) {
  .Call(r_mixed_gid, as.integer(inputs), as.matrix(discrete_posterior), as.matrix(continuous_posterior), as.matrix(discrete_prior), as.matrix(continuous_prior), as.character(continuous_estimator), as.integer(k))
}

mixed_representational_complexity <- function(avg, comparator = "min") {
  .nthwise_rep_complexity(avg, comparator)
}

mixed_alpha_synergistic_entropy <- function(discrete_vars, continuous_vars, alpha, idxs = NULL, num_samples = NULL, definition = "min", continuous_estimator = "gaussian", k = 3L, seed = 0L) {
  ns <- if (is.null(num_samples)) NULL else as.integer(num_samples)
  .Call(r_mixed_alpha_synergistic_entropy, as.matrix(discrete_vars), as.matrix(continuous_vars), as.integer(alpha), idxs, ns, as.character(definition), as.character(continuous_estimator), as.integer(k), as.integer(seed))
}

mixed_partial_entropy_spectra <- function(discrete_vars, continuous_vars, idxs = NULL, num_samples = NULL, definition = "min", continuous_estimator = "gaussian", k = 3L, seed = 0L) {
  ns <- if (is.null(num_samples)) NULL else as.integer(num_samples)
  .Call(r_mixed_partial_entropy_spectra, as.matrix(discrete_vars), as.matrix(continuous_vars), idxs, ns, as.character(definition), as.character(continuous_estimator), as.integer(k), as.integer(seed))
}

mixed_partial_kl_spectra <- function(discrete_posterior, continuous_posterior, discrete_prior, continuous_prior, idxs = NULL, num_samples = NULL, definition = "min", continuous_estimator = "gaussian", k = 3L, seed = 0L) {
  ns <- if (is.null(num_samples)) NULL else as.integer(num_samples)
  .Call(r_mixed_partial_kl_spectra, as.matrix(discrete_posterior), as.matrix(continuous_posterior), as.matrix(discrete_prior), as.matrix(continuous_prior), idxs, ns, as.character(definition), as.character(continuous_estimator), as.integer(k), as.integer(seed))
}

mixed_partial_tc_spectra <- function(discrete_vars, continuous_vars, idxs = NULL, num_samples = NULL, definition = "min", continuous_estimator = "gaussian", k = 3L, seed = 0L) {
  ns <- if (is.null(num_samples)) NULL else as.integer(num_samples)
  .Call(r_mixed_partial_tc_spectra, as.matrix(discrete_vars), as.matrix(continuous_vars), idxs, ns, as.character(definition), as.character(continuous_estimator), as.integer(k), as.integer(seed))
}

mixed_partial_info_spectra <- function(inputs, target, discrete_vars, continuous_vars, num_samples = NULL, definition = "min", continuous_estimator = "gaussian", k = 3L, seed = 0L) {
  ns <- if (is.null(num_samples)) NULL else as.integer(num_samples)
  .Call(r_mixed_partial_info_spectra, as.integer(inputs), as.integer(target), as.matrix(discrete_vars), as.matrix(continuous_vars), ns, as.character(definition), as.character(continuous_estimator), as.integer(k), as.integer(seed))
}

mixed_shannon_entropy_rate <- function(discrete_vars, continuous_vars, idxs = NULL, lag = 1L, continuous_estimator = "gaussian", k = 3L) {
  .Call(r_mixed_shannon_ent_rate, as.matrix(discrete_vars), as.matrix(continuous_vars), idxs, as.integer(lag), as.character(continuous_estimator), as.integer(k))
}

mixed_mutual_information_rate <- function(idxs_x, idxs_y, discrete_vars, continuous_vars, lag = 1L, continuous_estimator = "gaussian", k = 3L) {
  .Call(r_mixed_mi_rate, as.integer(idxs_x), as.integer(idxs_y), as.matrix(discrete_vars), as.matrix(continuous_vars), as.integer(lag), as.character(continuous_estimator), as.integer(k))
}

mixed_total_correlation_rate <- function(discrete_vars, continuous_vars, idxs = NULL, lag = 1L, continuous_estimator = "gaussian", k = 3L) {
  .Call(r_mixed_tc_rate, as.matrix(discrete_vars), as.matrix(continuous_vars), idxs, as.integer(lag), as.character(continuous_estimator), as.integer(k))
}

mixed_dual_total_correlation_rate <- function(discrete_vars, continuous_vars, idxs = NULL, lag = 1L, continuous_estimator = "gaussian", k = 3L) {
  .Call(r_mixed_dtc_rate, as.matrix(discrete_vars), as.matrix(continuous_vars), idxs, as.integer(lag), as.character(continuous_estimator), as.integer(k))
}

mixed_s_information_rate <- function(discrete_vars, continuous_vars, idxs = NULL, lag = 1L, continuous_estimator = "gaussian", k = 3L) {
  .Call(r_mixed_sinfo_rate, as.matrix(discrete_vars), as.matrix(continuous_vars), idxs, as.integer(lag), as.character(continuous_estimator), as.integer(k))
}

mixed_o_information_rate <- function(discrete_vars, continuous_vars, idxs = NULL, lag = 1L, continuous_estimator = "gaussian", k = 3L) {
  .Call(r_mixed_oinfo_rate, as.matrix(discrete_vars), as.matrix(continuous_vars), idxs, as.integer(lag), as.character(continuous_estimator), as.integer(k))
}

mixed_information_decay <- function(discrete_vars, continuous_vars, lags = 1:16, target_idxs = NULL, source_idxs = NULL, mode = "node_to_system", continuous_estimator = "gaussian", k = 3L) {
  .Call(r_impact_mixed_decay, as.matrix(discrete_vars), as.matrix(continuous_vars), as.integer(lags), target_idxs, source_idxs, as.character(mode), as.character(continuous_estimator), as.integer(k))
}

mixed_information_impact <- function(discrete_vars, continuous_vars, lags = 1:16, target_idxs = NULL, source_idxs = NULL, mode = "node_to_system", model = "double_exp", horizon = "infinite", continuous_estimator = "gaussian", k = 3L) {
  .Call(r_impact_mixed, as.matrix(discrete_vars), as.matrix(continuous_vars), as.integer(lags), target_idxs, source_idxs, as.character(mode), as.character(model), as.character(horizon), as.character(continuous_estimator), as.integer(k))
}

mixed_asymptotic_information <- function(discrete_vars, continuous_vars, lags = 1:16, target_idxs = NULL, source_idxs = NULL, mode = "node_to_system", model = "double_exp", continuous_estimator = "gaussian", k = 3L) {
  .Call(r_impact_mixed_asymptotic, as.matrix(discrete_vars), as.matrix(continuous_vars), as.integer(lags), target_idxs, source_idxs, as.character(mode), as.character(model), as.character(continuous_estimator), as.integer(k))
}

# =========================================================================
# Impact
# =========================================================================

impact_fit_decay_curve <- function(lags, values, model = "double_exp", horizon = "infinite") {
  .Call(
    r_impact_fit_decay_curve,
    as.numeric(lags), as.numeric(values), as.character(model), as.character(horizon)
  )
}

impact_fit_decay_matrix <- function(mi_curves, lags = NULL, model = "double_exp", horizon = "infinite") {
  m <- as.matrix(mi_curves)
  lv <- if (is.null(lags)) seq(0, ncol(m) - 1) else as.numeric(lags)
  .Call(r_impact_fit_decay_matrix, m, lv, as.character(model), as.character(horizon))
}

impact_node_roles <- function(imp, asym) {
  if (is.matrix(imp) && is.matrix(asym)) {
    return(.Call(r_impact_node_roles, imp, asym))
  }
  .Call(r_impact_node_roles, as.numeric(imp), as.numeric(asym))
}

impact_exact_markov_decay <- function(transition_matrix, state_table, lags = 0:29, initial_dist = NULL, mode = "node_to_system") {
  .Call(
    r_impact_exact_markov_decay,
    as.matrix(transition_matrix), as.matrix(state_table), initial_dist,
    as.integer(lags), as.character(mode)
  )
}

impact_exact_markov <- function(transition_matrix, state_table, lags = 0:29, initial_dist = NULL, mode = "node_to_system", model = "double_exp", horizon = "infinite", partition = NULL) {
  if (!is.null(partition)) {
    return(.Call(
      r_impact_exact_markov_partitioned,
      as.matrix(transition_matrix), as.matrix(state_table), as.integer(partition), initial_dist,
      as.integer(lags), as.character(mode), as.character(model), as.character(horizon)
    ))
  }
  .Call(
    r_impact_exact_markov,
    as.matrix(transition_matrix), as.matrix(state_table), initial_dist,
    as.integer(lags), as.character(mode), as.character(model), as.character(horizon)
  )
}

impact_discrete_decay <- function(data, lags = 0:15, target_idxs = NULL, source_idxs = NULL, mode = "node_to_system", bias_correction = FALSE) {
  .Call(
    r_impact_discrete_decay,
    as.matrix(data), as.integer(lags), target_idxs, source_idxs,
    as.character(mode), as.logical(bias_correction)
  )
}

impact_discrete <- function(data, lags = 0:15, target_idxs = NULL, source_idxs = NULL, mode = "node_to_system", model = "double_exp", horizon = "infinite", bias_correction = FALSE) {
  .Call(
    r_impact_discrete,
    as.matrix(data), as.integer(lags), target_idxs, source_idxs,
    as.character(mode), as.character(model), as.character(horizon), as.logical(bias_correction)
  )
}

impact_partitioned_information_impact <- function(data, partition, lags = 0:15, target_idxs = NULL, source_idxs = NULL, mode = "node_to_system", model = "double_exp", horizon = "infinite", bias_correction = FALSE, min_samples = 20L) {
  .Call(
    r_impact_discrete_partitioned,
    as.matrix(data), as.integer(partition), as.integer(lags), target_idxs, source_idxs,
    as.character(mode), as.character(model), as.character(horizon),
    as.logical(bias_correction), as.integer(min_samples)
  )
}

impact_gaussian_decay <- function(data, lags = 1:16, target_idxs = NULL, source_idxs = NULL, mode = "node_to_system") {
  .Call(
    r_impact_gaussian_decay,
    as.matrix(data), as.integer(lags), target_idxs, source_idxs, as.character(mode)
  )
}

impact_gaussian <- function(data, lags = 1:16, target_idxs = NULL, source_idxs = NULL, mode = "node_to_system", model = "double_exp", horizon = "infinite") {
  .Call(
    r_impact_gaussian,
    as.matrix(data), as.integer(lags), target_idxs, source_idxs,
    as.character(mode), as.character(model), as.character(horizon)
  )
}

impact_mutual_information_decay <- function(conditional, snapshots) {
  .Call(r_impact_mi_decay_from_conditional, as.list(conditional), as.numeric(snapshots))
}

impact_pt_bayescount <- function(probs, nt) {
  .Call(r_impact_pt_bayescount, as.numeric(probs), as.integer(nt))
}

impact_panzeri_treves_decay_bias <- function(px, conditional, repeats) {
  .Call(r_impact_panzeri_treves_decay_bias, px, as.list(conditional), as.integer(repeats))
}

impact_hellinger_distance <- function(p1, p2) {
  .Call(r_impact_hellinger_distance, p1, p2)
}

impact_causal_impact <- function(p_nudge, p_ctrl, lags = NULL, model = "double_exp", horizon = "infinite", bits = TRUE) {
  lv <- if (is.null(lags)) NULL else as.numeric(lags)
  .Call(r_impact_causal_impact, p_nudge, p_ctrl, lv, as.character(model), as.character(horizon), as.logical(bits))
}

impact_from_conditional <- function(conditional, snapshots, repeats = NULL, lags = NULL, model = "double_exp", horizon = "infinite") {
  rep_arg <- if (is.null(repeats)) NULL else as.integer(repeats)
  lv <- if (is.null(lags)) NULL else as.numeric(lags)
  .Call(r_impact_from_conditional, as.list(conditional), as.numeric(snapshots), rep_arg, lv, as.character(model), as.character(horizon))
}

# =========================================================================
# ePID
# =========================================================================

epid_acib_embedding <- function(source, target, remainder, k_max = 12L, k_min = 2L, alpha = 0.5, loss_tol = 0.05, max_iter = 40L) {
  .Call(
    r_epid_acib,
    as.integer(source), as.integer(target), as.matrix(remainder),
    as.integer(k_max), as.integer(k_min), as.numeric(alpha),
    as.numeric(loss_tol), as.integer(max_iter)
  )
}

epid_cap_cardinality <- function(vals, max_cardinality = 5L) {
  .Call(r_epid_cap_cardinality, as.integer(vals), as.integer(max_cardinality))
}

epid_pair <- function(
    data,
    source_idx,
    target_idx,
    remainder_idxs = NULL,
    max_remainder_vars = NULL,
    redundancy = "mmi",
    k_max = 12L,
    k_min = 2L,
    alpha = 0.5,
    loss_tol = 0.05,
    max_iter = 40L,
    max_cardinality = 5L
) {
  mr <- if (is.null(max_remainder_vars)) NULL else as.integer(max_remainder_vars)
  mc <- if (is.null(max_cardinality)) NULL else as.integer(max_cardinality)
  .Call(
    r_epid_pair,
    as.matrix(data), as.integer(source_idx), as.integer(target_idx),
    remainder_idxs, mr, as.character(redundancy),
    as.integer(k_max), as.integer(k_min), as.numeric(alpha),
    as.numeric(loss_tol), as.integer(max_iter), mc
  )
}

epid_network <- function(
    data,
    max_remainder_vars = NULL,
    redundancy = "mmi",
    k_max = 12L,
    k_min = 2L,
    alpha = 0.5,
    loss_tol = 0.05,
    max_iter = 40L,
    max_cardinality = 5L
) {
  mr <- if (is.null(max_remainder_vars)) NULL else as.integer(max_remainder_vars)
  mc <- if (is.null(max_cardinality)) NULL else as.integer(max_cardinality)
  .Call(
    r_epid_network,
    as.matrix(data), mr, as.character(redundancy),
    as.integer(k_max), as.integer(k_min), as.numeric(alpha),
    as.numeric(loss_tol), as.integer(max_iter), mc
  )
}

epid_amalgamate_multivariate_pid <- function(pid_atoms, focal_idx) {
  .Call(r_epid_amalgamate_pid, pid_atoms, as.integer(focal_idx))
}
