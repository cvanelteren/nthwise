/*
 * nthwise.h — C99 FFI header for nthwise multivariate information theory.
 *
 * Copyright 2026 Casper van Elteren
 * Licensed under the Apache License, Version 2.0.
 *
 * Conventions:
 * - All 2D and 3D buffers use contiguous row-major (C-order) layout.
 * - Variable indices are 0-based (size_t).
 * - All fallible functions return nthwise_status_t (NTHWISE_OK == 0 on success).
 *   On failure, call nthwise_last_error() on the same thread for a description.
 * - Optional output buffers (such as out_local, out_spectral) may be NULL when
 *   only the scalar summary is needed.
 * - Opaque handles returned via out_* pointers must be released with their
 *   matching nthwise_*_free() destructor (safe to call on NULL).
 */

#ifndef NTHWISE_H
#define NTHWISE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Status codes & error reporting
 * ========================================================================= */

typedef int32_t nthwise_status_t;

#define NTHWISE_OK               ((nthwise_status_t)0)
#define NTHWISE_ERR_INVALID_ARG  ((nthwise_status_t)1)
#define NTHWISE_ERR_COMPUTATION  ((nthwise_status_t)2)
#define NTHWISE_ERR_NULL_PTR     ((nthwise_status_t)3)
#define NTHWISE_ERR_PANIC        ((nthwise_status_t)4)

const char *nthwise_version(void);
const char *nthwise_last_error(void);
void nthwise_clear_error(void);

/* =========================================================================
 * Opaque handle forward declarations & POD structs
 * ========================================================================= */

typedef struct nthwise_discrete_dist_t nthwise_discrete_dist_t;
typedef struct nthwise_lattice_t nthwise_lattice_t;
typedef struct nthwise_decomp_result_t nthwise_decomp_result_t;
typedef struct nthwise_flow_t nthwise_flow_t;
typedef struct nthwise_higher_order_result_t nthwise_higher_order_result_t;
typedef struct nthwise_sa_result_t nthwise_sa_result_t;
typedef struct nthwise_csd_result_t nthwise_csd_result_t;
typedef struct nthwise_decay_fit_t nthwise_decay_fit_t;
typedef struct nthwise_impact_result_t nthwise_impact_result_t;
typedef struct nthwise_partitioned_impact_result_t nthwise_partitioned_impact_result_t;
typedef struct nthwise_causal_impact_result_t nthwise_causal_impact_result_t;
typedef struct nthwise_acib_result_t nthwise_acib_result_t;
typedef struct nthwise_epid_pair_result_t nthwise_epid_pair_result_t;
typedef struct nthwise_epid_network_result_t nthwise_epid_network_result_t;

typedef struct nthwise_idep_result_t {
    double unq0;
    double unq1;
    double red;
    double syn;
} nthwise_idep_result_t;

typedef struct nthwise_amalgamated_pid_t {
    double unique_source;
    double unique_remainder;
    double redundant;
    double synergistic;
} nthwise_amalgamated_pid_t;

typedef struct nthwise_flow_config_t {
    size_t num_layers;
    size_t hidden_features;
    double dropout_probability;
    uint64_t seed;
} nthwise_flow_config_t;

typedef struct nthwise_train_config_t {
    size_t batch_size;
    double lr;
    size_t num_epochs;
    double weight_decay;
    double convergence_threshold;
    double alpha;
    bool verbose;
    uint64_t seed;
} nthwise_train_config_t;

typedef struct nthwise_acib_summary_t {
    size_t n_samples;
    size_t k_realized;
    size_t n_unique_remainder;
    double cmi_full;
    double cmi_embedded;
    double relative_cmi_loss;
    double mi_rem_full;
    double mi_rem_embedded;
} nthwise_acib_summary_t;

typedef struct nthwise_epid_pair_summary_t {
    size_t source_idx;
    size_t target_idx;
    size_t n_samples;
    size_t k_realized;
    double redundant;
    double unique_source;
    double unique_remainder;
    double synergistic;
    double total_mi;
    double target_entropy;
    double share_redundant;
    double share_unique_source;
    double share_unique_remainder;
    double share_synergistic;
    double cmi;
    double ncmi;
    double cmi_embedded;
    double relative_cmi_loss;
} nthwise_epid_pair_summary_t;

typedef double (*nthwise_sa_callback_t)(
    const size_t *idxs,
    size_t n_idxs,
    void *user_data
);

nthwise_flow_config_t nthwise_flow_config_default(void);
nthwise_train_config_t nthwise_train_config_default(void);

/* =========================================================================
 * Decomposition result handle accessors
 * ========================================================================= */

void nthwise_decomp_free(nthwise_decomp_result_t *res);
size_t nthwise_decomp_n_atoms(const nthwise_decomp_result_t *res);
bool nthwise_decomp_is_product(const nthwise_decomp_result_t *res);
bool nthwise_decomp_has_local(const nthwise_decomp_result_t *res);
bool nthwise_decomp_is_local_discrete(const nthwise_decomp_result_t *res);
size_t nthwise_decomp_n_local_samples(const nthwise_decomp_result_t *res);
size_t nthwise_decomp_local_state_width(const nthwise_decomp_result_t *res);
double nthwise_decomp_atom_avg(const nthwise_decomp_result_t *res, size_t atom_idx);
nthwise_status_t nthwise_decomp_copy_avg(const nthwise_decomp_result_t *res, double *out_avg);
size_t nthwise_decomp_atom_label(
    const nthwise_decomp_result_t *res,
    size_t atom_idx,
    char *buf,
    size_t buf_len
);
size_t nthwise_decomp_atom_n_sources(
    const nthwise_decomp_result_t *res,
    size_t atom_idx,
    size_t side
);
size_t nthwise_decomp_atom_source_len(
    const nthwise_decomp_result_t *res,
    size_t atom_idx,
    size_t side,
    size_t src_idx
);
nthwise_status_t nthwise_decomp_atom_source_copy(
    const nthwise_decomp_result_t *res,
    size_t atom_idx,
    size_t side,
    size_t src_idx,
    size_t *out_vars
);
nthwise_status_t nthwise_decomp_copy_local_continuous(
    const nthwise_decomp_result_t *res,
    size_t atom_idx,
    double *out_values
);
nthwise_status_t nthwise_decomp_copy_local_discrete(
    const nthwise_decomp_result_t *res,
    int64_t *out_states,
    double *out_values
);
nthwise_status_t nthwise_decomp_representational_complexity(
    const nthwise_decomp_result_t *res,
    bool use_max,
    double *out_val
);
nthwise_status_t nthwise_representational_complexity_from_labels(
    const char *const *atom_labels,
    const double *values,
    size_t n_atoms,
    bool use_max,
    double *out_val
);

/* =========================================================================
 * Lattices
 * ========================================================================= */

nthwise_status_t nthwise_lattice_single(size_t num_inputs, nthwise_lattice_t **out_lattice);
nthwise_status_t nthwise_lattice_product(
    size_t num_inputs,
    size_t num_target,
    nthwise_lattice_t **out_lattice
);
void nthwise_lattice_free(nthwise_lattice_t *lattice);
size_t nthwise_lattice_len(const nthwise_lattice_t *lattice);
bool nthwise_lattice_is_product(const nthwise_lattice_t *lattice);
size_t nthwise_lattice_top_idx(const nthwise_lattice_t *lattice);
size_t nthwise_lattice_bottom_idx(const nthwise_lattice_t *lattice);
nthwise_status_t nthwise_lattice_copy_distances(
    const nthwise_lattice_t *lattice,
    size_t *out_distances
);
size_t nthwise_lattice_atom_label(
    const nthwise_lattice_t *lattice,
    size_t node_idx,
    char *buf,
    size_t buf_len
);
size_t nthwise_lattice_n_children(const nthwise_lattice_t *lattice, size_t node_idx);
nthwise_status_t nthwise_lattice_copy_children(
    const nthwise_lattice_t *lattice,
    size_t node_idx,
    size_t *out_children
);
size_t nthwise_lattice_n_descendants(const nthwise_lattice_t *lattice, size_t node_idx);
nthwise_status_t nthwise_lattice_copy_descendants(
    const nthwise_lattice_t *lattice,
    size_t node_idx,
    size_t *out_descendants
);
nthwise_status_t nthwise_lattice_mobius_scalar(
    const nthwise_lattice_t *lattice,
    const double *total_info,
    size_t len,
    double *out_pi
);
nthwise_status_t nthwise_lattice_mobius_vec(
    const nthwise_lattice_t *lattice,
    const double *total_info,
    size_t n_nodes,
    size_t n_samples,
    double *out_pi
);

/* =========================================================================
 * Discrete estimators (in bits, unless noted)
 * ========================================================================= */

nthwise_status_t nthwise_discrete_dist_new(
    size_t n_states,
    size_t n_vars,
    const int64_t *states_rowmajor,
    const double *probs,
    nthwise_discrete_dist_t **out_dist
);
void nthwise_discrete_dist_free(nthwise_discrete_dist_t *dist);
size_t nthwise_discrete_dist_n_states(const nthwise_discrete_dist_t *dist);
size_t nthwise_discrete_dist_n_vars(const nthwise_discrete_dist_t *dist);
nthwise_status_t nthwise_discrete_dist_copy(
    const nthwise_discrete_dist_t *dist,
    int64_t *out_states_rowmajor,
    double *out_probs
);
nthwise_status_t nthwise_discrete_construct_joint_dist(
    const int64_t *data,
    size_t n_vars,
    size_t n_samples,
    nthwise_discrete_dist_t **out_dist
);
nthwise_status_t nthwise_discrete_generate_closed_dist(
    size_t n,
    uint64_t seed,
    nthwise_discrete_dist_t **out_dist
);
nthwise_status_t nthwise_discrete_marginal_dist(
    const nthwise_discrete_dist_t *dist,
    const size_t *idxs,
    size_t n_idxs,
    nthwise_discrete_dist_t **out_dist
);
nthwise_status_t nthwise_discrete_dirichlet_probs(
    const int64_t *data,
    size_t n_vars,
    size_t n_samples,
    const char *prior_name,
    const double *prior_custom,
    size_t prior_custom_len,
    const int64_t *alphabet_rowmajor,
    size_t alphabet_len,
    nthwise_discrete_dist_t **out_dist
);
nthwise_status_t nthwise_discrete_maxent_dist(
    const nthwise_discrete_dist_t *dist,
    const size_t *constraints_flat,
    const size_t *constraint_lens,
    size_t n_constraints,
    bool has_order,
    size_t order,
    size_t max_iters,
    double tol,
    nthwise_discrete_dist_t **out_dist
);

nthwise_status_t nthwise_discrete_shannon_entropy(
    const nthwise_discrete_dist_t *dist,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_discrete_conditional_entropy(
    const nthwise_discrete_dist_t *dist,
    const size_t *idxs_x,
    size_t n_x,
    const size_t *idxs_y,
    size_t n_y,
    double *out_avg
);
nthwise_status_t nthwise_discrete_mutual_information(
    const nthwise_discrete_dist_t *dist,
    const size_t *idxs_x,
    size_t n_x,
    const size_t *idxs_y,
    size_t n_y,
    double *out_avg
);
nthwise_status_t nthwise_discrete_conditional_mutual_information(
    const nthwise_discrete_dist_t *dist,
    const size_t *idxs_x,
    size_t n_x,
    const size_t *idxs_y,
    size_t n_y,
    const size_t *idxs_z,
    size_t n_z,
    double *out_avg
);
nthwise_status_t nthwise_discrete_kl_divergence(
    const nthwise_discrete_dist_t *post,
    const nthwise_discrete_dist_t *prior,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_discrete_total_correlation(
    const nthwise_discrete_dist_t *dist,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_discrete_delta_k(
    const nthwise_discrete_dist_t *dist,
    int64_t k,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_discrete_s_information(
    const nthwise_discrete_dist_t *dist,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_discrete_dual_total_correlation(
    const nthwise_discrete_dist_t *dist,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_discrete_o_information(
    const nthwise_discrete_dist_t *dist,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_discrete_description_complexity(
    const nthwise_discrete_dist_t *dist,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_discrete_co_information(
    const nthwise_discrete_dist_t *dist,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_discrete_tse_complexity(
    const nthwise_discrete_dist_t *dist,
    size_t num_samples,
    uint64_t seed,
    double *out_val
);
nthwise_status_t nthwise_discrete_connected_information(
    const nthwise_discrete_dist_t *dist,
    bool has_max_order,
    size_t maximum_order,
    double *out_vals,
    size_t *out_len
);

nthwise_status_t nthwise_discrete_ped(
    const nthwise_discrete_dist_t *dist,
    const char *redundancy_function,
    nthwise_decomp_result_t **out_res
);
nthwise_status_t nthwise_discrete_pid(
    const nthwise_discrete_dist_t *dist,
    const size_t *inputs,
    size_t n_inputs,
    const size_t *target,
    size_t n_target,
    const char *redundancy_function,
    nthwise_decomp_result_t **out_res
);
nthwise_status_t nthwise_discrete_phiid(
    const nthwise_discrete_dist_t *dist,
    const size_t *inputs,
    size_t n_inputs,
    const size_t *target,
    size_t n_target,
    const char *redundancy_function,
    nthwise_decomp_result_t **out_res
);
nthwise_status_t nthwise_discrete_gid(
    const nthwise_discrete_dist_t *post,
    const nthwise_discrete_dist_t *prior,
    const char *redundancy_function,
    nthwise_decomp_result_t **out_res
);
nthwise_status_t nthwise_discrete_idep_pid(
    const nthwise_discrete_dist_t *dist,
    const size_t *input_0,
    size_t n_input_0,
    const size_t *input_1,
    size_t n_input_1,
    const size_t *target,
    size_t n_target,
    nthwise_idep_result_t *out_res
);

nthwise_status_t nthwise_discrete_alpha_synergistic_entropy(
    const nthwise_discrete_dist_t *dist,
    size_t alpha,
    bool has_num_samples,
    size_t num_samples,
    const char *definition,
    uint64_t seed,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_discrete_partial_entropy_spectra(
    const nthwise_discrete_dist_t *dist,
    bool has_num_samples,
    size_t num_samples,
    const char *definition,
    uint64_t seed,
    double *out_avg,
    double *out_local_rowmajor
);
nthwise_status_t nthwise_discrete_partial_kl_spectra(
    const nthwise_discrete_dist_t *post,
    const nthwise_discrete_dist_t *prior,
    bool has_num_samples,
    size_t num_samples,
    const char *definition,
    uint64_t seed,
    double *out_avg,
    double *out_local_rowmajor
);
nthwise_status_t nthwise_discrete_partial_tc_spectra(
    const nthwise_discrete_dist_t *dist,
    bool has_num_samples,
    size_t num_samples,
    const char *definition,
    uint64_t seed,
    double *out_avg,
    double *out_local_rowmajor
);
nthwise_status_t nthwise_discrete_partial_info_spectra(
    const nthwise_discrete_dist_t *dist,
    const size_t *inputs,
    size_t n_inputs,
    const size_t *target,
    size_t n_target,
    bool has_num_samples,
    size_t num_samples,
    const char *definition,
    uint64_t seed,
    double *out_vals
);

nthwise_status_t nthwise_discrete_lz_complexity(
    const uint64_t *seq,
    size_t len,
    double *out_val
);
nthwise_status_t nthwise_discrete_lz_mutual_information(
    const uint64_t *x,
    const uint64_t *y,
    size_t len,
    double *out_val
);
nthwise_status_t nthwise_discrete_conditional_lz_complexity(
    const uint64_t *x,
    const uint64_t *y,
    size_t len,
    double *out_val
);
nthwise_status_t nthwise_discrete_lz_total_correlation(
    const int64_t *data,
    size_t n_vars,
    size_t n_samples,
    double *out_val
);
nthwise_status_t nthwise_discrete_lz_delta_k(
    int64_t k,
    const int64_t *data,
    size_t n_vars,
    size_t n_samples,
    double *out_val
);
nthwise_status_t nthwise_discrete_lz_dual_total_correlation(
    const int64_t *data,
    size_t n_vars,
    size_t n_samples,
    double *out_val
);
nthwise_status_t nthwise_discrete_lz_s_information(
    const int64_t *data,
    size_t n_vars,
    size_t n_samples,
    double *out_val
);
nthwise_status_t nthwise_discrete_lz_o_information(
    const int64_t *data,
    size_t n_vars,
    size_t n_samples,
    double *out_val
);
nthwise_status_t nthwise_discrete_cross_lz_complexity(
    const uint64_t *x,
    size_t x_len,
    const uint64_t *y,
    size_t y_len,
    const char *method,
    double *out_val
);

nthwise_status_t nthwise_discrete_miller_madow_entropy(
    const int64_t *data,
    size_t n_vars,
    size_t n_samples,
    double *out_val
);
nthwise_status_t nthwise_discrete_grassberger_entropy(
    const int64_t *data,
    size_t n_vars,
    size_t n_samples,
    double *out_val
);
nthwise_status_t nthwise_discrete_chao_shen_entropy(
    const int64_t *data,
    size_t n_vars,
    size_t n_samples,
    double *out_val
);
nthwise_status_t nthwise_discrete_dirichlet_entropy(
    const int64_t *data,
    size_t n_vars,
    size_t n_samples,
    const int64_t *alphabet_rowmajor,
    size_t alphabet_len,
    bool has_alpha,
    double alpha,
    double *out_val
);
nthwise_status_t nthwise_discrete_panzeri_treves_mi(
    const int64_t *data,
    size_t n_vars,
    size_t n_samples,
    const size_t *idxs_x,
    size_t n_x,
    const size_t *idxs_y,
    size_t n_y,
    double *out_val
);

/* =========================================================================
 * Gaussian estimators (in nats; data shape is (n_vars, n_samples))
 * ========================================================================= */

nthwise_status_t nthwise_gaussian_estimate_covariance(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    double *out_cov
);
nthwise_status_t nthwise_gaussian_covariance_to_correlation(
    const double *cov,
    size_t n_vars,
    double *out_corr
);
nthwise_status_t nthwise_gaussian_correlation_to_mi(
    const double *cov,
    size_t n_vars,
    double *out_mi
);
nthwise_status_t nthwise_gaussian_copula_transform(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    double *out_z,
    double *out_ranks
);

nthwise_status_t nthwise_gaussian_differential_entropy(
    const double *cov,
    size_t n_vars,
    const size_t *idxs,
    size_t n_idxs,
    double *out_val
);
nthwise_status_t nthwise_gaussian_local_differential_entropy(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    const double *cov,
    const size_t *idxs,
    size_t n_idxs,
    double *out_local
);
nthwise_status_t nthwise_gaussian_local_differential_entropy_1d(
    const double *data,
    size_t n_samples,
    double *out_local
);
nthwise_status_t nthwise_gaussian_conditional_entropy(
    const double *cov,
    size_t n_vars,
    const size_t *idxs_x,
    size_t n_x,
    const size_t *idxs_y,
    size_t n_y,
    double *out_val
);
nthwise_status_t nthwise_gaussian_local_conditional_entropy(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    const double *cov,
    const size_t *idxs_x,
    size_t n_x,
    const size_t *idxs_y,
    size_t n_y,
    double *out_local
);
nthwise_status_t nthwise_gaussian_mutual_information(
    const double *cov,
    size_t n_vars,
    const size_t *idxs_x,
    size_t n_x,
    const size_t *idxs_y,
    size_t n_y,
    double *out_val
);
nthwise_status_t nthwise_gaussian_local_mutual_information(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    const double *cov,
    const size_t *idxs_x,
    size_t n_x,
    const size_t *idxs_y,
    size_t n_y,
    double *out_local
);
nthwise_status_t nthwise_gaussian_conditional_mutual_information(
    const double *cov,
    size_t n_vars,
    const size_t *idxs_x,
    size_t n_x,
    const size_t *idxs_y,
    size_t n_y,
    const size_t *idxs_z,
    size_t n_z,
    double *out_val
);
nthwise_status_t nthwise_gaussian_local_conditional_mutual_information(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    const double *cov,
    const size_t *idxs_x,
    size_t n_x,
    const size_t *idxs_y,
    size_t n_y,
    const size_t *idxs_z,
    size_t n_z,
    double *out_local
);
nthwise_status_t nthwise_gaussian_kl_divergence(
    const double *cov_posterior,
    const double *cov_prior,
    size_t n_vars,
    const double *mu_posterior,
    const double *mu_prior,
    double *out_val
);
nthwise_status_t nthwise_gaussian_local_kl_divergence(
    const double *cov_posterior,
    const double *cov_prior,
    const double *data,
    size_t n_vars,
    size_t n_samples,
    double *out_local
);

nthwise_status_t nthwise_gaussian_total_correlation(
    const double *cov,
    size_t n_vars,
    const size_t *idxs,
    size_t n_idxs,
    double *out_val
);
nthwise_status_t nthwise_gaussian_local_total_correlation(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    const double *cov,
    const size_t *idxs,
    size_t n_idxs,
    double *out_local
);
nthwise_status_t nthwise_gaussian_delta_k(
    int64_t k,
    const double *cov,
    size_t n_vars,
    const size_t *idxs,
    size_t n_idxs,
    double *out_val
);
nthwise_status_t nthwise_gaussian_local_delta_k(
    int64_t k,
    const double *data,
    size_t n_vars,
    size_t n_samples,
    const double *cov,
    const size_t *idxs,
    size_t n_idxs,
    double *out_local
);
nthwise_status_t nthwise_gaussian_s_information(
    const double *cov,
    size_t n_vars,
    const size_t *idxs,
    size_t n_idxs,
    double *out_val
);
nthwise_status_t nthwise_gaussian_local_s_information(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    const double *cov,
    const size_t *idxs,
    size_t n_idxs,
    double *out_local
);
nthwise_status_t nthwise_gaussian_dual_total_correlation(
    const double *cov,
    size_t n_vars,
    const size_t *idxs,
    size_t n_idxs,
    double *out_val
);
nthwise_status_t nthwise_gaussian_local_dual_total_correlation(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    const double *cov,
    const size_t *idxs,
    size_t n_idxs,
    double *out_local
);
nthwise_status_t nthwise_gaussian_o_information(
    const double *cov,
    size_t n_vars,
    const size_t *idxs,
    size_t n_idxs,
    double *out_val
);
nthwise_status_t nthwise_gaussian_neg_o_information(
    const double *cov,
    size_t n_vars,
    const size_t *idxs,
    size_t n_idxs,
    double *out_val
);
nthwise_status_t nthwise_gaussian_local_o_information(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    const double *cov,
    const size_t *idxs,
    size_t n_idxs,
    double *out_local
);
nthwise_status_t nthwise_gaussian_description_complexity(
    const double *cov,
    size_t n_vars,
    const size_t *idxs,
    size_t n_idxs,
    double *out_val
);
nthwise_status_t nthwise_gaussian_local_description_complexity(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    const double *cov,
    const size_t *idxs,
    size_t n_idxs,
    double *out_local
);
nthwise_status_t nthwise_gaussian_co_information(
    const double *cov,
    size_t n_vars,
    const size_t *idxs,
    size_t n_idxs,
    double *out_val
);
nthwise_status_t nthwise_gaussian_local_co_information(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    const double *cov,
    const size_t *idxs,
    size_t n_idxs,
    double *out_local
);
nthwise_status_t nthwise_gaussian_tse_complexity(
    const double *cov,
    size_t n_vars,
    size_t num_samples,
    uint64_t seed,
    double *out_val
);
nthwise_status_t nthwise_gaussian_connected_information(
    const double *cov,
    size_t n_vars,
    const size_t *idxs,
    size_t n_idxs,
    bool has_max_order,
    size_t maximum_order,
    double *out_vals,
    size_t *out_len
);

nthwise_status_t nthwise_gaussian_ped(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    const size_t *inputs,
    size_t n_inputs,
    const double *cov,
    nthwise_decomp_result_t **out_res
);
nthwise_status_t nthwise_gaussian_pid(
    const size_t *inputs,
    size_t n_inputs,
    const size_t *target,
    size_t n_target,
    const double *data,
    size_t n_vars,
    size_t n_samples,
    const double *cov,
    const char *redundancy_function,
    nthwise_decomp_result_t **out_res
);
nthwise_status_t nthwise_gaussian_phiid(
    const size_t *inputs,
    size_t n_inputs,
    const size_t *target,
    size_t n_target,
    const double *data,
    size_t n_vars,
    size_t n_samples,
    const double *cov,
    const char *redundancy_function,
    nthwise_decomp_result_t **out_res
);
nthwise_status_t nthwise_gaussian_gid(
    const size_t *inputs,
    size_t n_inputs,
    const double *data,
    size_t n_vars,
    size_t n_samples,
    const double *cov_posterior,
    const double *cov_prior,
    nthwise_decomp_result_t **out_res
);
nthwise_status_t nthwise_gaussian_idep_pid(
    const size_t *input_0,
    size_t n_input_0,
    const size_t *input_1,
    size_t n_input_1,
    const size_t *target,
    size_t n_target,
    const double *cov,
    const double *data,
    size_t n_vars,
    size_t n_samples,
    nthwise_idep_result_t *out_res
);

nthwise_status_t nthwise_gaussian_alpha_synergistic_entropy(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    const double *cov,
    const size_t *idxs,
    size_t n_idxs,
    size_t alpha,
    bool has_num_samples,
    size_t num_samples,
    const char *definition,
    uint64_t seed,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_gaussian_partial_entropy_spectra(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    const double *cov,
    const size_t *idxs,
    size_t n_idxs,
    bool has_num_samples,
    size_t num_samples,
    const char *definition,
    uint64_t seed,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_gaussian_partial_kl_spectra(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    const double *cov_posterior,
    const double *cov_prior,
    const size_t *idxs,
    size_t n_idxs,
    bool has_num_samples,
    size_t num_samples,
    const char *definition,
    uint64_t seed,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_gaussian_partial_tc_spectra(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    const double *cov,
    const size_t *idxs,
    size_t n_idxs,
    bool has_num_samples,
    size_t num_samples,
    const char *definition,
    uint64_t seed,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_gaussian_partial_info_spectra(
    const size_t *inputs,
    size_t n_inputs,
    const size_t *target,
    size_t n_target,
    const double *data,
    size_t n_vars,
    size_t n_samples,
    const double *cov,
    bool has_num_samples,
    size_t num_samples,
    const char *definition,
    uint64_t seed,
    double *out_avg,
    double *out_local
);

nthwise_status_t nthwise_gaussian_fftfreqs_hz(size_t nperseg, double fs, double *out_freqs);
nthwise_status_t nthwise_gaussian_construct_csd_tensor(
    const size_t *idxs,
    size_t n_idxs,
    const double *data,
    size_t n_vars,
    size_t n_samples,
    double fs,
    size_t nperseg,
    nthwise_csd_result_t **out_res
);
void nthwise_csd_result_free(nthwise_csd_result_t *res);
nthwise_status_t nthwise_csd_result_dims(
    const nthwise_csd_result_t *res,
    size_t *out_n_vars,
    size_t *out_n_freqs
);
nthwise_status_t nthwise_csd_result_copy(
    const nthwise_csd_result_t *res,
    double *out_real,
    double *out_imag,
    double *out_omega
);

nthwise_status_t nthwise_gaussian_differential_entropy_rate(
    const size_t *idxs,
    size_t n_idxs,
    const double *data,
    size_t n_vars,
    size_t n_samples,
    double fs,
    size_t nperseg,
    double *out_avg,
    double *out_spectral,
    size_t *out_n_freqs
);
nthwise_status_t nthwise_gaussian_mutual_information_rate(
    const size_t *idxs_x,
    size_t n_x,
    const size_t *idxs_y,
    size_t n_y,
    const double *data,
    size_t n_vars,
    size_t n_samples,
    double fs,
    size_t nperseg,
    double *out_avg,
    double *out_spectral,
    size_t *out_n_freqs
);
nthwise_status_t nthwise_gaussian_total_correlation_rate(
    const size_t *idxs,
    size_t n_idxs,
    const double *data,
    size_t n_vars,
    size_t n_samples,
    double fs,
    size_t nperseg,
    double *out_avg,
    double *out_spectral,
    size_t *out_n_freqs
);
nthwise_status_t nthwise_gaussian_k_wms_rate(
    const size_t *idxs,
    size_t n_idxs,
    int64_t k,
    const double *data,
    size_t n_vars,
    size_t n_samples,
    double fs,
    size_t nperseg,
    double *out_avg,
    double *out_spectral,
    size_t *out_n_freqs
);
nthwise_status_t nthwise_gaussian_s_information_rate(
    const size_t *idxs,
    size_t n_idxs,
    const double *data,
    size_t n_vars,
    size_t n_samples,
    double fs,
    size_t nperseg,
    double *out_avg,
    double *out_spectral,
    size_t *out_n_freqs
);
nthwise_status_t nthwise_gaussian_dual_total_correlation_rate(
    const size_t *idxs,
    size_t n_idxs,
    const double *data,
    size_t n_vars,
    size_t n_samples,
    double fs,
    size_t nperseg,
    double *out_avg,
    double *out_spectral,
    size_t *out_n_freqs
);
nthwise_status_t nthwise_gaussian_o_information_rate(
    const size_t *idxs,
    size_t n_idxs,
    const double *data,
    size_t n_vars,
    size_t n_samples,
    double fs,
    size_t nperseg,
    double *out_avg,
    double *out_spectral,
    size_t *out_n_freqs
);

nthwise_status_t nthwise_gaussian_maxent_covariance(
    const double *cov,
    size_t n_vars,
    const size_t *constraints_flat,
    const size_t *constraint_lens,
    size_t n_constraints,
    bool has_order,
    size_t order,
    size_t max_iters,
    double tol,
    double *out_cov
);
nthwise_status_t nthwise_gaussian_irreducible_synergy(
    const double *cov,
    size_t n_vars,
    const size_t *inputs,
    size_t n_inputs,
    bool *out_flag
);
nthwise_status_t nthwise_gaussian_simulated_annealing(
    const double *cov,
    size_t n_vars,
    const char *objective,
    size_t size,
    double temperature,
    double cooling_rate,
    double min_temperature,
    size_t iters_per_temperature,
    size_t convergence_window,
    double convergence_threshold,
    uint64_t seed,
    nthwise_sa_result_t **out_res
);
nthwise_status_t nthwise_gaussian_simulated_annealing_callback(
    const double *cov,
    size_t n_vars,
    nthwise_sa_callback_t callback,
    void *user_data,
    size_t size,
    double temperature,
    double cooling_rate,
    double min_temperature,
    size_t iters_per_temperature,
    size_t convergence_window,
    double convergence_threshold,
    uint64_t seed,
    nthwise_sa_result_t **out_res
);
void nthwise_sa_result_free(nthwise_sa_result_t *res);
double nthwise_sa_result_best_val(const nthwise_sa_result_t *res);
size_t nthwise_sa_result_set_len(const nthwise_sa_result_t *res);
size_t nthwise_sa_result_trace_len(const nthwise_sa_result_t *res);
nthwise_status_t nthwise_sa_result_copy(
    const nthwise_sa_result_t *res,
    size_t *out_best_set,
    double *out_trace
);

/* =========================================================================
 * KNN estimators (in nats; data shape is (n_vars, n_samples))
 * ========================================================================= */

nthwise_status_t nthwise_knn_differential_entropy(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    size_t k,
    const size_t *idxs,
    size_t n_idxs,
    double p,
    double noise_level,
    uint64_t seed,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_knn_conditional_entropy(
    const size_t *idxs_x,
    size_t n_x,
    const size_t *idxs_y,
    size_t n_y,
    size_t k,
    const double *data,
    size_t n_vars,
    size_t n_samples,
    double p,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_knn_mutual_information(
    const size_t *idxs_x,
    size_t n_x,
    const size_t *idxs_y,
    size_t n_y,
    size_t k,
    const double *data,
    size_t n_vars,
    size_t n_samples,
    size_t algorithm,
    double p,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_knn_mutual_information_1(
    const size_t *idxs_x,
    size_t n_x,
    const size_t *idxs_y,
    size_t n_y,
    size_t k,
    const double *data,
    size_t n_vars,
    size_t n_samples,
    double p,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_knn_mutual_information_2(
    const size_t *idxs_x,
    size_t n_x,
    const size_t *idxs_y,
    size_t n_y,
    size_t k,
    const double *data,
    size_t n_vars,
    size_t n_samples,
    double p,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_knn_conditional_mutual_information(
    const size_t *idxs_x,
    size_t n_x,
    const size_t *idxs_y,
    size_t n_y,
    const size_t *idxs_z,
    size_t n_z,
    size_t k,
    const double *data,
    size_t n_vars,
    size_t n_samples,
    double p,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_knn_kl_divergence(
    const double *posterior_data,
    size_t n_vars,
    size_t n_post_samples,
    const double *prior_data,
    size_t n_prior_samples,
    size_t k,
    double p,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_knn_total_correlation(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    size_t k,
    const size_t *idxs,
    size_t n_idxs,
    size_t algorithm,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_knn_total_correlation_1(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    size_t k,
    const size_t *idxs,
    size_t n_idxs,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_knn_total_correlation_2(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    size_t k,
    const size_t *idxs,
    size_t n_idxs,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_knn_local_precompute_sources(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    size_t k,
    double p,
    double *out_values
);
nthwise_status_t nthwise_knn_dual_total_correlation(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    size_t k,
    const size_t *idxs,
    size_t n_idxs,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_knn_s_information(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    size_t k,
    const size_t *idxs,
    size_t n_idxs,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_knn_o_information(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    size_t k,
    const size_t *idxs,
    size_t n_idxs,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_knn_description_complexity(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    size_t k,
    const size_t *idxs,
    size_t n_idxs,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_knn_co_information(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    size_t k,
    const size_t *idxs,
    size_t n_idxs,
    double p,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_knn_tse_complexity(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    size_t k,
    size_t num_samples,
    const size_t *idxs,
    size_t n_idxs,
    size_t algorithm,
    uint64_t seed,
    double *out_val
);
nthwise_status_t nthwise_knn_connected_information(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    size_t k,
    const size_t *idxs,
    size_t n_idxs,
    bool has_max_order,
    size_t maximum_order,
    bool has_n_bins,
    size_t n_bins,
    double *out_vals,
    size_t *out_len
);
nthwise_status_t nthwise_knn_ped(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    size_t k,
    const size_t *inputs,
    size_t n_inputs,
    double p,
    nthwise_decomp_result_t **out_res
);
nthwise_status_t nthwise_knn_pid(
    const size_t *inputs,
    size_t n_inputs,
    const size_t *target,
    size_t n_target,
    const double *data,
    size_t n_vars,
    size_t n_samples,
    size_t k,
    const char *redundancy_function,
    size_t algorithm,
    double p,
    nthwise_decomp_result_t **out_res
);
nthwise_status_t nthwise_knn_phiid(
    const size_t *inputs,
    size_t n_inputs,
    const size_t *target,
    size_t n_target,
    const double *data,
    size_t n_vars,
    size_t n_samples,
    size_t k,
    const char *redundancy_function,
    size_t algorithm,
    double p,
    nthwise_decomp_result_t **out_res
);
nthwise_status_t nthwise_knn_gid(
    const size_t *inputs,
    size_t n_inputs,
    const double *posterior_data,
    size_t n_vars,
    size_t n_post_samples,
    const double *prior_data,
    size_t n_prior_samples,
    size_t k,
    double p,
    nthwise_decomp_result_t **out_res
);
nthwise_status_t nthwise_knn_idep_pid(
    const size_t *input_0,
    size_t n_input_0,
    const size_t *input_1,
    size_t n_input_1,
    const size_t *target,
    size_t n_target,
    const double *data,
    size_t n_vars,
    size_t n_samples,
    size_t k,
    size_t algorithm,
    double p,
    bool has_n_bins,
    size_t n_bins,
    uint64_t seed,
    nthwise_idep_result_t *out_res
);
nthwise_status_t nthwise_knn_alpha_synergistic_entropy(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    size_t k,
    const size_t *idxs,
    size_t n_idxs,
    size_t alpha,
    bool has_num_samples,
    size_t num_samples,
    const char *definition,
    double p,
    uint64_t seed,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_knn_partial_entropy_spectra(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    size_t k,
    const size_t *idxs,
    size_t n_idxs,
    bool has_num_samples,
    size_t num_samples,
    const char *definition,
    double p,
    uint64_t seed,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_knn_partial_kl_spectra(
    const double *posterior_data,
    size_t n_vars,
    size_t n_post_samples,
    const double *prior_data,
    size_t n_prior_samples,
    size_t k,
    const size_t *idxs,
    size_t n_idxs,
    bool has_num_samples,
    size_t num_samples,
    const char *definition,
    double p,
    uint64_t seed,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_knn_partial_tc_spectra(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    size_t k,
    const size_t *idxs,
    size_t n_idxs,
    bool has_num_samples,
    size_t num_samples,
    const char *definition,
    double p,
    uint64_t seed,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_knn_partial_info_spectra(
    const size_t *inputs,
    size_t n_inputs,
    const size_t *target,
    size_t n_target,
    const double *data,
    size_t n_vars,
    size_t n_samples,
    size_t k,
    bool has_num_samples,
    size_t num_samples,
    const char *definition,
    double p,
    uint64_t seed,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_knn_sample_entropy(
    size_t idx,
    const double *data,
    size_t n_vars,
    size_t n_samples,
    size_t m,
    double r,
    bool normalize_r,
    double norm,
    double *out_val
);
nthwise_status_t nthwise_knn_cross_sample_entropy(
    size_t idx_x,
    size_t idx_y,
    const double *data,
    size_t n_vars,
    size_t n_samples,
    size_t m,
    double r,
    double norm,
    double *out_val
);
nthwise_status_t nthwise_knn_differential_entropy_rate(
    const size_t *idxs,
    size_t n_idxs,
    const double *data,
    size_t n_vars,
    size_t n_samples,
    size_t k,
    size_t lag,
    double p,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_knn_mutual_information_rate(
    const size_t *idxs_x,
    size_t n_x,
    const size_t *idxs_y,
    size_t n_y,
    const double *data,
    size_t n_vars,
    size_t n_samples,
    size_t k,
    size_t lag,
    double p,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_knn_total_correlation_rate(
    const size_t *idxs,
    size_t n_idxs,
    const double *data,
    size_t n_vars,
    size_t n_samples,
    size_t k,
    size_t lag,
    double p,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_knn_dual_total_correlation_rate(
    const size_t *idxs,
    size_t n_idxs,
    const double *data,
    size_t n_vars,
    size_t n_samples,
    size_t k,
    size_t lag,
    double p,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_knn_s_information_rate(
    const size_t *idxs,
    size_t n_idxs,
    const double *data,
    size_t n_vars,
    size_t n_samples,
    size_t k,
    size_t lag,
    double p,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_knn_o_information_rate(
    const size_t *idxs,
    size_t n_idxs,
    const double *data,
    size_t n_vars,
    size_t n_samples,
    size_t k,
    size_t lag,
    double p,
    double *out_avg,
    double *out_local
);

/* =========================================================================
 * Neural normalizing-flow estimators (in nats; data shape is (n_samples, n_vars))
 * ========================================================================= */

nthwise_status_t nthwise_flow_new(
    size_t dim,
    size_t dim_context,
    const nthwise_flow_config_t *flow_cfg,
    nthwise_flow_t **out_flow
);
void nthwise_flow_free(nthwise_flow_t *flow);
size_t nthwise_flow_dim(const nthwise_flow_t *flow);
size_t nthwise_flow_dim_context(const nthwise_flow_t *flow);
nthwise_status_t nthwise_flow_fit(
    nthwise_flow_t *flow,
    const double *data,
    size_t n_samples,
    const double *context,
    const nthwise_train_config_t *train_cfg
);
nthwise_status_t nthwise_flow_log_prob(
    const nthwise_flow_t *flow,
    const double *data,
    size_t n_samples,
    const double *context,
    double *out_log_prob
);
nthwise_status_t nthwise_flow_evaluate(
    const nthwise_flow_t *flow,
    const double *data,
    size_t n_samples,
    const double *context,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_flow_sample(
    const nthwise_flow_t *flow,
    size_t n_samples,
    const double *context,
    uint64_t seed,
    double *out_samples
);

nthwise_status_t nthwise_neural_differential_entropy(
    const size_t *idxs,
    size_t n_idxs,
    const double *data,
    size_t n_samples,
    size_t n_vars,
    const double *data_test,
    size_t n_test,
    const nthwise_flow_config_t *flow_cfg,
    const nthwise_train_config_t *train_cfg,
    double *out_avg,
    double *out_local,
    nthwise_flow_t **out_flow
);
nthwise_status_t nthwise_neural_conditional_entropy(
    const size_t *idxs_x,
    size_t n_x,
    const size_t *idxs_y,
    size_t n_y,
    const double *data,
    size_t n_samples,
    size_t n_vars,
    const double *data_test,
    size_t n_test,
    const nthwise_flow_config_t *flow_cfg,
    const nthwise_train_config_t *train_cfg,
    double *out_avg,
    double *out_local,
    nthwise_flow_t **out_flow
);
nthwise_status_t nthwise_neural_mutual_information(
    const size_t *idxs_x,
    size_t n_x,
    const size_t *idxs_y,
    size_t n_y,
    const double *data,
    size_t n_samples,
    size_t n_vars,
    const double *data_test,
    size_t n_test,
    const nthwise_flow_config_t *flow_cfg,
    const nthwise_train_config_t *train_cfg,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_neural_conditional_mutual_information(
    const size_t *idxs_x,
    size_t n_x,
    const size_t *idxs_y,
    size_t n_y,
    const size_t *idxs_z,
    size_t n_z,
    const double *data,
    size_t n_samples,
    size_t n_vars,
    const double *data_test,
    size_t n_test,
    const nthwise_flow_config_t *flow_cfg,
    const nthwise_train_config_t *train_cfg,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_neural_kl_divergence(
    const nthwise_flow_t *flow_posterior,
    const nthwise_flow_t *flow_prior,
    size_t n_samples,
    uint64_t seed,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_neural_total_correlation(
    const size_t *idxs,
    size_t n_idxs,
    const double *data,
    size_t n_samples,
    size_t n_vars,
    const double *data_test,
    size_t n_test,
    const nthwise_flow_config_t *flow_cfg,
    const nthwise_train_config_t *train_cfg,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_neural_dual_total_correlation(
    const size_t *idxs,
    size_t n_idxs,
    const double *data,
    size_t n_samples,
    size_t n_vars,
    const double *data_test,
    size_t n_test,
    const nthwise_flow_config_t *flow_cfg,
    const nthwise_train_config_t *train_cfg,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_neural_s_information(
    const size_t *idxs,
    size_t n_idxs,
    const double *data,
    size_t n_samples,
    size_t n_vars,
    const double *data_test,
    size_t n_test,
    const nthwise_flow_config_t *flow_cfg,
    const nthwise_train_config_t *train_cfg,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_neural_o_information(
    const size_t *idxs,
    size_t n_idxs,
    const double *data,
    size_t n_samples,
    size_t n_vars,
    const double *data_test,
    size_t n_test,
    const nthwise_flow_config_t *flow_cfg,
    const nthwise_train_config_t *train_cfg,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_neural_description_complexity(
    const size_t *idxs,
    size_t n_idxs,
    const double *data,
    size_t n_samples,
    size_t n_vars,
    const double *data_test,
    size_t n_test,
    const nthwise_flow_config_t *flow_cfg,
    const nthwise_train_config_t *train_cfg,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_neural_co_information(
    const size_t *idxs,
    size_t n_idxs,
    const double *data,
    size_t n_samples,
    size_t n_vars,
    const double *data_test,
    size_t n_test,
    const nthwise_flow_config_t *flow_cfg,
    const nthwise_train_config_t *train_cfg,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_neural_higher_order_information(
    const size_t *idxs,
    size_t n_idxs,
    const double *data,
    size_t n_samples,
    size_t n_vars,
    const double *data_test,
    size_t n_test,
    const nthwise_flow_config_t *flow_cfg,
    const nthwise_train_config_t *train_cfg,
    nthwise_higher_order_result_t **out_res
);
void nthwise_higher_order_free(nthwise_higher_order_result_t *res);
size_t nthwise_higher_order_n_samples(const nthwise_higher_order_result_t *res);
nthwise_status_t nthwise_higher_order_get_avgs(
    const nthwise_higher_order_result_t *res,
    double *out_tc,
    double *out_dtc,
    double *out_sinfo,
    double *out_oinfo
);
nthwise_status_t nthwise_higher_order_copy_ptw(
    const nthwise_higher_order_result_t *res,
    double *out_tc,
    double *out_dtc,
    double *out_sinfo,
    double *out_oinfo
);
nthwise_status_t nthwise_neural_tse_complexity(
    const size_t *idxs,
    size_t n_idxs,
    size_t num_samples,
    const double *data,
    size_t n_samples,
    size_t n_vars,
    const double *data_test,
    size_t n_test,
    const nthwise_flow_config_t *flow_cfg,
    const nthwise_train_config_t *train_cfg,
    uint64_t seed,
    double *out_val
);
nthwise_status_t nthwise_neural_connected_information(
    const size_t *idxs,
    size_t n_idxs,
    const double *data,
    size_t n_samples,
    size_t n_vars,
    const double *data_test,
    size_t n_test,
    bool has_max_order,
    size_t maximum_order,
    const nthwise_flow_config_t *flow_cfg,
    const nthwise_train_config_t *train_cfg,
    size_t n_flow_samples,
    bool has_n_bins,
    size_t n_bins,
    uint64_t seed,
    double *out_vals,
    size_t *out_len
);
nthwise_status_t nthwise_neural_ped(
    const double *data,
    size_t n_samples,
    size_t n_vars,
    const size_t *inputs,
    size_t n_inputs,
    const double *data_test,
    size_t n_test,
    const nthwise_flow_config_t *flow_cfg,
    const nthwise_train_config_t *train_cfg,
    nthwise_decomp_result_t **out_res
);
nthwise_status_t nthwise_neural_pid(
    const size_t *inputs,
    size_t n_inputs,
    const size_t *target,
    size_t n_target,
    const double *data,
    size_t n_samples,
    size_t n_vars,
    const double *data_test,
    size_t n_test,
    const char *redundancy_function,
    const nthwise_flow_config_t *flow_cfg,
    const nthwise_train_config_t *train_cfg,
    nthwise_decomp_result_t **out_res
);
nthwise_status_t nthwise_neural_phiid(
    const size_t *inputs,
    size_t n_inputs,
    const size_t *target,
    size_t n_target,
    const double *data,
    size_t n_samples,
    size_t n_vars,
    const double *data_test,
    size_t n_test,
    const char *redundancy_function,
    const nthwise_flow_config_t *flow_cfg,
    const nthwise_train_config_t *train_cfg,
    nthwise_decomp_result_t **out_res
);
nthwise_status_t nthwise_neural_gid(
    const size_t *inputs,
    size_t n_inputs,
    const double *data_posterior,
    size_t n_post,
    size_t n_vars,
    const double *data_prior,
    size_t n_prior,
    const double *data_eval,
    size_t n_eval,
    const nthwise_flow_config_t *flow_cfg,
    const nthwise_train_config_t *train_cfg,
    nthwise_decomp_result_t **out_res
);
nthwise_status_t nthwise_neural_idep_pid(
    const size_t *input_0,
    size_t n_input_0,
    const size_t *input_1,
    size_t n_input_1,
    const size_t *target,
    size_t n_target,
    const double *data,
    size_t n_samples,
    size_t n_vars,
    const double *data_test,
    size_t n_test,
    const nthwise_flow_config_t *flow_cfg,
    const nthwise_train_config_t *train_cfg,
    bool has_n_bins,
    size_t n_bins,
    uint64_t seed,
    nthwise_idep_result_t *out_res
);
nthwise_status_t nthwise_neural_alpha_synergistic_entropy(
    const size_t *idxs,
    size_t n_idxs,
    const double *data,
    size_t n_samples,
    size_t n_vars,
    const double *data_test,
    size_t n_test,
    size_t alpha,
    bool has_num_samples,
    size_t num_samples,
    const char *definition,
    const nthwise_flow_config_t *flow_cfg,
    const nthwise_train_config_t *train_cfg,
    uint64_t seed,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_neural_partial_entropy_spectra(
    const size_t *idxs,
    size_t n_idxs,
    const double *data,
    size_t n_samples,
    size_t n_vars,
    const double *data_test,
    size_t n_test,
    bool has_num_samples,
    size_t num_samples,
    const char *definition,
    const nthwise_flow_config_t *flow_cfg,
    const nthwise_train_config_t *train_cfg,
    uint64_t seed,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_neural_partial_kl_spectra(
    const size_t *idxs,
    size_t n_idxs,
    const double *data_posterior,
    size_t n_post,
    size_t n_vars,
    const double *data_prior,
    size_t n_prior,
    const double *data_eval,
    size_t n_eval,
    bool has_num_samples,
    size_t num_samples,
    const char *definition,
    const nthwise_flow_config_t *flow_cfg,
    const nthwise_train_config_t *train_cfg,
    uint64_t seed,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_neural_partial_tc_spectra(
    const size_t *idxs,
    size_t n_idxs,
    const double *data,
    size_t n_samples,
    size_t n_vars,
    const double *data_test,
    size_t n_test,
    bool has_num_samples,
    size_t num_samples,
    const char *definition,
    const nthwise_flow_config_t *flow_cfg,
    const nthwise_train_config_t *train_cfg,
    uint64_t seed,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_neural_partial_info_spectra(
    const size_t *inputs,
    size_t n_inputs,
    const size_t *target,
    size_t n_target,
    const double *data,
    size_t n_samples,
    size_t n_vars,
    const double *data_test,
    size_t n_test,
    bool has_num_samples,
    size_t num_samples,
    const char *definition,
    const nthwise_flow_config_t *flow_cfg,
    const nthwise_train_config_t *train_cfg,
    uint64_t seed,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_neural_differential_entropy_rate(
    const size_t *idxs,
    size_t n_idxs,
    const double *data,
    size_t n_samples,
    size_t n_vars,
    size_t lag,
    const double *data_test,
    size_t n_test,
    const nthwise_flow_config_t *flow_cfg,
    const nthwise_train_config_t *train_cfg,
    double *out_avg,
    double *out_local,
    nthwise_flow_t **out_flow
);
nthwise_status_t nthwise_neural_mutual_information_rate(
    const size_t *idxs_x,
    size_t n_x,
    const size_t *idxs_y,
    size_t n_y,
    const double *data,
    size_t n_samples,
    size_t n_vars,
    size_t lag,
    const double *data_test,
    size_t n_test,
    const nthwise_flow_config_t *flow_cfg,
    const nthwise_train_config_t *train_cfg,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_neural_total_correlation_rate(
    const size_t *idxs,
    size_t n_idxs,
    const double *data,
    size_t n_samples,
    size_t n_vars,
    size_t lag,
    const double *data_test,
    size_t n_test,
    const nthwise_flow_config_t *flow_cfg,
    const nthwise_train_config_t *train_cfg,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_neural_dual_total_correlation_rate(
    const size_t *idxs,
    size_t n_idxs,
    const double *data,
    size_t n_samples,
    size_t n_vars,
    size_t lag,
    const double *data_test,
    size_t n_test,
    const nthwise_flow_config_t *flow_cfg,
    const nthwise_train_config_t *train_cfg,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_neural_s_information_rate(
    const size_t *idxs,
    size_t n_idxs,
    const double *data,
    size_t n_samples,
    size_t n_vars,
    size_t lag,
    const double *data_test,
    size_t n_test,
    const nthwise_flow_config_t *flow_cfg,
    const nthwise_train_config_t *train_cfg,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_neural_o_information_rate(
    const size_t *idxs,
    size_t n_idxs,
    const double *data,
    size_t n_samples,
    size_t n_vars,
    size_t lag,
    const double *data_test,
    size_t n_test,
    const nthwise_flow_config_t *flow_cfg,
    const nthwise_train_config_t *train_cfg,
    double *out_avg,
    double *out_local
);

/* =========================================================================
 * Mixed discrete-continuous estimators (in nats; (n_vars, n_samples))
 * ========================================================================= */

nthwise_status_t nthwise_mixed_shannon_entropy(
    const int64_t *discrete_vars,
    size_t n_disc,
    const double *continuous_vars,
    size_t n_cont,
    size_t n_samples,
    const char *continuous_estimator,
    size_t k,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_mixed_conditional_entropy(
    const int64_t *discrete_vars,
    size_t n_disc,
    const double *continuous_vars,
    size_t n_cont,
    size_t n_samples,
    const char *conditional,
    const char *continuous_estimator,
    size_t k,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_mixed_mutual_information(
    const int64_t *discrete_vars,
    size_t n_disc,
    const double *continuous_vars,
    size_t n_cont,
    size_t n_samples,
    const char *continuous_estimator,
    size_t k,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_mixed_conditional_mutual_information(
    const size_t *idxs_x,
    size_t n_x,
    const size_t *idxs_y,
    size_t n_y,
    const size_t *idxs_z,
    size_t n_z,
    const int64_t *discrete_vars,
    size_t n_disc,
    const double *continuous_vars,
    size_t n_cont,
    size_t n_samples,
    const char *continuous_estimator,
    size_t k,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_mixed_kl_divergence(
    const int64_t *discrete_posterior,
    size_t n_disc,
    const double *continuous_posterior,
    size_t n_cont,
    size_t n_post_samples,
    const int64_t *discrete_prior,
    const double *continuous_prior,
    size_t n_prior_samples,
    const char *continuous_estimator,
    size_t k,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_mixed_total_correlation(
    const int64_t *discrete_vars,
    size_t n_disc,
    const double *continuous_vars,
    size_t n_cont,
    size_t n_samples,
    const size_t *idxs,
    size_t n_idxs,
    const char *continuous_estimator,
    size_t k,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_mixed_dual_total_correlation(
    const int64_t *discrete_vars,
    size_t n_disc,
    const double *continuous_vars,
    size_t n_cont,
    size_t n_samples,
    const size_t *idxs,
    size_t n_idxs,
    const char *continuous_estimator,
    size_t k,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_mixed_s_information(
    const int64_t *discrete_vars,
    size_t n_disc,
    const double *continuous_vars,
    size_t n_cont,
    size_t n_samples,
    const size_t *idxs,
    size_t n_idxs,
    const char *continuous_estimator,
    size_t k,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_mixed_o_information(
    const int64_t *discrete_vars,
    size_t n_disc,
    const double *continuous_vars,
    size_t n_cont,
    size_t n_samples,
    const size_t *idxs,
    size_t n_idxs,
    const char *continuous_estimator,
    size_t k,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_mixed_description_complexity(
    const int64_t *discrete_vars,
    size_t n_disc,
    const double *continuous_vars,
    size_t n_cont,
    size_t n_samples,
    const size_t *idxs,
    size_t n_idxs,
    const char *continuous_estimator,
    size_t k,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_mixed_co_information(
    const int64_t *discrete_vars,
    size_t n_disc,
    const double *continuous_vars,
    size_t n_cont,
    size_t n_samples,
    const size_t *idxs,
    size_t n_idxs,
    const char *continuous_estimator,
    size_t k,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_mixed_tse_complexity(
    const int64_t *discrete_vars,
    size_t n_disc,
    const double *continuous_vars,
    size_t n_cont,
    size_t n_samples,
    size_t num_samples,
    const size_t *idxs,
    size_t n_idxs,
    const char *continuous_estimator,
    size_t k,
    uint64_t seed,
    double *out_val
);
nthwise_status_t nthwise_mixed_connected_information(
    const int64_t *discrete_vars,
    size_t n_disc,
    const double *continuous_vars,
    size_t n_cont,
    size_t n_samples,
    const size_t *idxs,
    size_t n_idxs,
    bool has_max_order,
    size_t maximum_order,
    const char *continuous_estimator,
    size_t k,
    bool has_n_bins,
    size_t n_bins,
    double *out_vals,
    size_t *out_len
);
nthwise_status_t nthwise_mixed_ped(
    const int64_t *discrete_vars,
    size_t n_disc,
    const double *continuous_vars,
    size_t n_cont,
    size_t n_samples,
    const size_t *inputs,
    size_t n_inputs,
    const char *continuous_estimator,
    size_t k,
    nthwise_decomp_result_t **out_res
);
nthwise_status_t nthwise_mixed_pid(
    const size_t *inputs,
    size_t n_inputs,
    const size_t *target,
    size_t n_target,
    const int64_t *discrete_vars,
    size_t n_disc,
    const double *continuous_vars,
    size_t n_cont,
    size_t n_samples,
    const char *redundancy_function,
    const char *continuous_estimator,
    size_t k,
    nthwise_decomp_result_t **out_res
);
nthwise_status_t nthwise_mixed_phiid(
    const size_t *inputs,
    size_t n_inputs,
    const size_t *target,
    size_t n_target,
    const int64_t *discrete_vars,
    size_t n_disc,
    const double *continuous_vars,
    size_t n_cont,
    size_t n_samples,
    const char *redundancy_function,
    const char *continuous_estimator,
    size_t k,
    nthwise_decomp_result_t **out_res
);
nthwise_status_t nthwise_mixed_gid(
    const size_t *inputs,
    size_t n_inputs,
    const int64_t *discrete_posterior,
    size_t n_disc,
    const double *continuous_posterior,
    size_t n_cont,
    size_t n_post_samples,
    const int64_t *discrete_prior,
    const double *continuous_prior,
    size_t n_prior_samples,
    const char *continuous_estimator,
    size_t k,
    nthwise_decomp_result_t **out_res
);
nthwise_status_t nthwise_mixed_idep_pid(
    const size_t *input_0,
    size_t n_input_0,
    const size_t *input_1,
    size_t n_input_1,
    const size_t *target,
    size_t n_target,
    const int64_t *discrete_vars,
    size_t n_disc,
    const double *continuous_vars,
    size_t n_cont,
    size_t n_samples,
    const char *continuous_estimator,
    size_t k,
    bool has_n_bins,
    size_t n_bins,
    uint64_t seed,
    nthwise_idep_result_t *out_res
);
nthwise_status_t nthwise_mixed_alpha_synergistic_entropy(
    const int64_t *discrete_vars,
    size_t n_disc,
    const double *continuous_vars,
    size_t n_cont,
    size_t n_samples,
    const size_t *idxs,
    size_t n_idxs,
    size_t alpha,
    bool has_num_samples,
    size_t num_samples,
    const char *definition,
    const char *continuous_estimator,
    size_t k,
    uint64_t seed,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_mixed_partial_entropy_spectra(
    const int64_t *discrete_vars,
    size_t n_disc,
    const double *continuous_vars,
    size_t n_cont,
    size_t n_samples,
    const size_t *idxs,
    size_t n_idxs,
    bool has_num_samples,
    size_t num_samples,
    const char *definition,
    const char *continuous_estimator,
    size_t k,
    uint64_t seed,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_mixed_partial_kl_spectra(
    const int64_t *discrete_posterior,
    size_t n_disc,
    const double *continuous_posterior,
    size_t n_cont,
    size_t n_post_samples,
    const int64_t *discrete_prior,
    const double *continuous_prior,
    size_t n_prior_samples,
    const size_t *idxs,
    size_t n_idxs,
    bool has_num_samples,
    size_t num_samples,
    const char *definition,
    const char *continuous_estimator,
    size_t k,
    uint64_t seed,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_mixed_partial_tc_spectra(
    const int64_t *discrete_vars,
    size_t n_disc,
    const double *continuous_vars,
    size_t n_cont,
    size_t n_samples,
    const size_t *idxs,
    size_t n_idxs,
    bool has_num_samples,
    size_t num_samples,
    const char *definition,
    const char *continuous_estimator,
    size_t k,
    uint64_t seed,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_mixed_partial_info_spectra(
    const size_t *inputs,
    size_t n_inputs,
    const size_t *target,
    size_t n_target,
    const int64_t *discrete_vars,
    size_t n_disc,
    const double *continuous_vars,
    size_t n_cont,
    size_t n_samples,
    bool has_num_samples,
    size_t num_samples,
    const char *definition,
    const char *continuous_estimator,
    size_t k,
    uint64_t seed,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_mixed_shannon_entropy_rate(
    const size_t *idxs,
    size_t n_idxs,
    const int64_t *discrete_vars,
    size_t n_disc,
    const double *continuous_vars,
    size_t n_cont,
    size_t n_samples,
    size_t lag,
    const char *continuous_estimator,
    size_t k,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_mixed_mutual_information_rate(
    const size_t *idxs_x,
    size_t n_x,
    const size_t *idxs_y,
    size_t n_y,
    const int64_t *discrete_vars,
    size_t n_disc,
    const double *continuous_vars,
    size_t n_cont,
    size_t n_samples,
    size_t lag,
    const char *continuous_estimator,
    size_t k,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_mixed_total_correlation_rate(
    const size_t *idxs,
    size_t n_idxs,
    const int64_t *discrete_vars,
    size_t n_disc,
    const double *continuous_vars,
    size_t n_cont,
    size_t n_samples,
    size_t lag,
    const char *continuous_estimator,
    size_t k,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_mixed_dual_total_correlation_rate(
    const size_t *idxs,
    size_t n_idxs,
    const int64_t *discrete_vars,
    size_t n_disc,
    const double *continuous_vars,
    size_t n_cont,
    size_t n_samples,
    size_t lag,
    const char *continuous_estimator,
    size_t k,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_mixed_s_information_rate(
    const size_t *idxs,
    size_t n_idxs,
    const int64_t *discrete_vars,
    size_t n_disc,
    const double *continuous_vars,
    size_t n_cont,
    size_t n_samples,
    size_t lag,
    const char *continuous_estimator,
    size_t k,
    double *out_avg,
    double *out_local
);
nthwise_status_t nthwise_mixed_o_information_rate(
    const size_t *idxs,
    size_t n_idxs,
    const int64_t *discrete_vars,
    size_t n_disc,
    const double *continuous_vars,
    size_t n_cont,
    size_t n_samples,
    size_t lag,
    const char *continuous_estimator,
    size_t k,
    double *out_avg,
    double *out_local
);

/* =========================================================================
 * Dynamical Information Impact & Asymptotic Information
 * ========================================================================= */

void nthwise_decay_fit_free(nthwise_decay_fit_t *fit);
double nthwise_decay_fit_impact(const nthwise_decay_fit_t *fit);
double nthwise_decay_fit_asymptotic(const nthwise_decay_fit_t *fit);
double nthwise_decay_fit_mse(const nthwise_decay_fit_t *fit);
size_t nthwise_decay_fit_n_params(const nthwise_decay_fit_t *fit);
size_t nthwise_decay_fit_n_lags(const nthwise_decay_fit_t *fit);
nthwise_status_t nthwise_decay_fit_copy(
    const nthwise_decay_fit_t *fit,
    double *out_params,
    double *out_fitted
);

void nthwise_impact_result_free(nthwise_impact_result_t *res);
size_t nthwise_impact_result_n_nodes(const nthwise_impact_result_t *res);
size_t nthwise_impact_result_n_lags(const nthwise_impact_result_t *res);
size_t nthwise_impact_result_n_params(const nthwise_impact_result_t *res, size_t node_idx);
nthwise_status_t nthwise_impact_result_copy(
    const nthwise_impact_result_t *res,
    double *out_impact,
    double *out_asymptotic,
    double *out_roles,
    double *out_mi_curves,
    double *out_fitted_curves,
    double *out_mse,
    double *out_lags
);
nthwise_status_t nthwise_impact_result_copy_params(
    const nthwise_impact_result_t *res,
    size_t node_idx,
    double *out_params
);

void nthwise_partitioned_impact_result_free(nthwise_partitioned_impact_result_t *res);
nthwise_status_t nthwise_partitioned_impact_result_dims(
    const nthwise_partitioned_impact_result_t *res,
    size_t *out_n_partitions,
    size_t *out_n_nodes,
    size_t *out_n_lags
);
nthwise_status_t nthwise_partitioned_impact_result_copy(
    const nthwise_partitioned_impact_result_t *res,
    int64_t *out_partitions,
    double *out_impact,
    double *out_asymptotic,
    double *out_roles,
    double *out_mi_curves,
    double *out_fitted_curves,
    double *out_mse,
    double *out_lags
);

void nthwise_causal_impact_result_free(nthwise_causal_impact_result_t *res);
nthwise_status_t nthwise_causal_impact_result_info(
    const nthwise_causal_impact_result_t *res,
    double *out_impact,
    double *out_asymptotic,
    double *out_mse,
    size_t *out_n_lags,
    size_t *out_n_nodes,
    size_t *out_n_params
);
nthwise_status_t nthwise_causal_impact_result_copy(
    const nthwise_causal_impact_result_t *res,
    double *out_params,
    double *out_fitted,
    double *out_kl_per_node,
    double *out_kl_total
);

nthwise_status_t nthwise_impact_fit_decay_curve(
    const double *lags,
    const double *values,
    size_t n_lags,
    const char *model,
    const char *horizon,
    nthwise_decay_fit_t **out_fit
);
nthwise_status_t nthwise_impact_fit_decay_matrix(
    const double *mi_curves,
    size_t n_nodes,
    size_t n_lags,
    const double *lags,
    const char *model,
    const char *horizon,
    nthwise_impact_result_t **out_res
);
nthwise_status_t nthwise_impact_node_roles(
    const double *imp,
    const double *asym,
    size_t n_nodes,
    double *out_roles
);
nthwise_status_t nthwise_impact_node_roles_partitioned(
    const double *imp,
    const double *asym,
    size_t n_partitions,
    size_t n_nodes,
    double *out_roles
);
nthwise_status_t nthwise_impact_exact_markov_decay(
    const double *transition_matrix,
    size_t n_joint_states,
    const int64_t *state_table,
    size_t n_nodes,
    const double *initial_dist,
    const size_t *lags,
    size_t n_lags,
    const char *mode,
    double *out_mi_curves
);
nthwise_status_t nthwise_impact_exact_markov(
    const double *transition_matrix,
    size_t n_joint_states,
    const int64_t *state_table,
    size_t n_nodes,
    const double *initial_dist,
    const size_t *lags,
    size_t n_lags,
    const char *mode,
    const char *model,
    const char *horizon,
    nthwise_impact_result_t **out_res
);
nthwise_status_t nthwise_impact_exact_markov_partitioned(
    const double *transition_matrix,
    size_t n_joint_states,
    const int64_t *state_table,
    size_t n_nodes,
    const int64_t *partition,
    const double *initial_dist,
    const size_t *lags,
    size_t n_lags,
    const char *mode,
    const char *model,
    const char *horizon,
    nthwise_partitioned_impact_result_t **out_res
);
nthwise_status_t nthwise_impact_discrete_partitioned(
    const int64_t *data,
    size_t n_vars,
    size_t n_samples,
    const int64_t *partition,
    const size_t *lags,
    size_t n_lags,
    const size_t *target_idxs,
    size_t n_targets,
    const size_t *source_idxs,
    size_t n_sources,
    const char *mode,
    const char *model,
    const char *horizon,
    bool bias_correction,
    size_t min_samples,
    nthwise_partitioned_impact_result_t **out_res
);
nthwise_status_t nthwise_impact_mi_decay_from_conditional(
    const double *conditionals_4d,
    size_t n_snapshots,
    size_t n_lags,
    size_t n_nodes,
    size_t n_states,
    const double *snapshot_probs,
    double *out_px,
    double *out_mi
);
nthwise_status_t nthwise_impact_pt_bayescount(
    const double *probs,
    size_t len,
    size_t nt,
    double *out_val
);
nthwise_status_t nthwise_impact_panzeri_treves_decay_bias(
    const double *px,
    const double *conditionals_4d,
    size_t n_snapshots,
    size_t n_lags,
    size_t n_nodes,
    size_t n_states,
    size_t repeats,
    double *out_bias
);
nthwise_status_t nthwise_impact_hellinger_distance_curve(
    const double *p1,
    const double *p2,
    size_t n_lags,
    size_t n_nodes,
    size_t n_states,
    double *out_dist
);
nthwise_status_t nthwise_impact_causal_impact(
    const double *p_nudge,
    const double *p_ctrl,
    size_t n_lags,
    size_t n_nodes,
    size_t n_states,
    const double *lags,
    const char *model,
    const char *horizon,
    bool bits,
    nthwise_causal_impact_result_t **out_res
);
nthwise_status_t nthwise_impact_discrete_decay(
    const int64_t *data,
    size_t n_vars,
    size_t n_samples,
    const size_t *lags,
    size_t n_lags,
    const size_t *target_idxs,
    size_t n_targets,
    const size_t *source_idxs,
    size_t n_sources,
    const char *mode,
    bool bias_correction,
    double *out_mi_curves
);
nthwise_status_t nthwise_impact_discrete(
    const int64_t *data,
    size_t n_vars,
    size_t n_samples,
    const size_t *lags,
    size_t n_lags,
    const size_t *target_idxs,
    size_t n_targets,
    const size_t *source_idxs,
    size_t n_sources,
    const char *mode,
    const char *model,
    const char *horizon,
    bool bias_correction,
    nthwise_impact_result_t **out_res
);
nthwise_status_t nthwise_impact_gaussian_decay(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    const size_t *lags,
    size_t n_lags,
    const size_t *target_idxs,
    size_t n_targets,
    const size_t *source_idxs,
    size_t n_sources,
    const char *mode,
    double *out_mi_curves
);
nthwise_status_t nthwise_impact_gaussian(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    const size_t *lags,
    size_t n_lags,
    const size_t *target_idxs,
    size_t n_targets,
    const size_t *source_idxs,
    size_t n_sources,
    const char *mode,
    const char *model,
    const char *horizon,
    nthwise_impact_result_t **out_res
);
nthwise_status_t nthwise_impact_knn_decay(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    const size_t *lags,
    size_t n_lags,
    size_t k,
    const size_t *target_idxs,
    size_t n_targets,
    const size_t *source_idxs,
    size_t n_sources,
    const char *mode,
    size_t algorithm,
    double p,
    double *out_mi_curves
);
nthwise_status_t nthwise_impact_knn(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    const size_t *lags,
    size_t n_lags,
    size_t k,
    const size_t *target_idxs,
    size_t n_targets,
    const size_t *source_idxs,
    size_t n_sources,
    const char *mode,
    const char *model,
    const char *horizon,
    size_t algorithm,
    double p,
    nthwise_impact_result_t **out_res
);
nthwise_status_t nthwise_impact_neural_decay(
    const double *data,
    size_t n_samples,
    size_t n_vars,
    const size_t *lags,
    size_t n_lags,
    const size_t *target_idxs,
    size_t n_targets,
    const size_t *source_idxs,
    size_t n_sources,
    const char *mode,
    const nthwise_flow_config_t *flow_cfg,
    const nthwise_train_config_t *train_cfg,
    double *out_mi_curves
);
nthwise_status_t nthwise_impact_neural(
    const double *data,
    size_t n_samples,
    size_t n_vars,
    const size_t *lags,
    size_t n_lags,
    const size_t *target_idxs,
    size_t n_targets,
    const size_t *source_idxs,
    size_t n_sources,
    const char *mode,
    const char *model,
    const char *horizon,
    const nthwise_flow_config_t *flow_cfg,
    const nthwise_train_config_t *train_cfg,
    nthwise_impact_result_t **out_res
);
nthwise_status_t nthwise_impact_mixed_decay(
    const int64_t *discrete_vars,
    size_t n_disc,
    const double *continuous_vars,
    size_t n_cont,
    size_t n_samples,
    const size_t *lags,
    size_t n_lags,
    const size_t *target_idxs,
    size_t n_targets,
    const size_t *source_idxs,
    size_t n_sources,
    const char *mode,
    const char *continuous_estimator,
    size_t k,
    double *out_mi_curves
);
nthwise_status_t nthwise_impact_mixed(
    const int64_t *discrete_vars,
    size_t n_disc,
    const double *continuous_vars,
    size_t n_cont,
    size_t n_samples,
    const size_t *lags,
    size_t n_lags,
    const size_t *target_idxs,
    size_t n_targets,
    const size_t *source_idxs,
    size_t n_sources,
    const char *mode,
    const char *model,
    const char *horizon,
    const char *continuous_estimator,
    size_t k,
    nthwise_impact_result_t **out_res
);
nthwise_status_t nthwise_impact_from_conditional(
    const double *conditionals_4d,
    const double *snapshot_probs,
    size_t n_snapshots,
    size_t n_lags,
    size_t n_nodes,
    size_t n_states,
    bool has_repeats,
    size_t repeats,
    const double *lags,
    const char *model,
    const char *horizon,
    nthwise_impact_result_t **out_res,
    double *out_px
);
nthwise_status_t nthwise_impact_discrete_asymptotic(
    const int64_t *data,
    size_t n_vars,
    size_t n_samples,
    const size_t *lags,
    size_t n_lags,
    const size_t *target_idxs,
    size_t n_targets,
    const size_t *source_idxs,
    size_t n_sources,
    const char *mode,
    const char *model,
    bool bias_correction,
    double *out_asymptotic
);
nthwise_status_t nthwise_impact_gaussian_asymptotic(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    const size_t *lags,
    size_t n_lags,
    const size_t *target_idxs,
    size_t n_targets,
    const size_t *source_idxs,
    size_t n_sources,
    const char *mode,
    const char *model,
    double *out_asymptotic
);
nthwise_status_t nthwise_impact_knn_asymptotic(
    const double *data,
    size_t n_vars,
    size_t n_samples,
    const size_t *lags,
    size_t n_lags,
    size_t k,
    const size_t *target_idxs,
    size_t n_targets,
    const size_t *source_idxs,
    size_t n_sources,
    const char *mode,
    const char *model,
    size_t algorithm,
    double p,
    double *out_asymptotic
);
nthwise_status_t nthwise_impact_neural_asymptotic(
    const double *data,
    size_t n_samples,
    size_t n_vars,
    const size_t *lags,
    size_t n_lags,
    const size_t *target_idxs,
    size_t n_targets,
    const size_t *source_idxs,
    size_t n_sources,
    const char *mode,
    const char *model,
    const nthwise_flow_config_t *flow_cfg,
    const nthwise_train_config_t *train_cfg,
    double *out_asymptotic
);
nthwise_status_t nthwise_impact_mixed_asymptotic(
    const int64_t *discrete_vars,
    size_t n_disc,
    const double *continuous_vars,
    size_t n_cont,
    size_t n_samples,
    const size_t *lags,
    size_t n_lags,
    const size_t *target_idxs,
    size_t n_targets,
    const size_t *source_idxs,
    size_t n_sources,
    const char *mode,
    const char *model,
    const char *continuous_estimator,
    size_t k,
    double *out_asymptotic
);

/* =========================================================================
 * Embedding-based Partial Information Decomposition (ePID)
 * ========================================================================= */

void nthwise_acib_result_free(nthwise_acib_result_t *res);
nthwise_status_t nthwise_acib_result_summary(
    const nthwise_acib_result_t *res,
    nthwise_acib_summary_t *out
);
nthwise_status_t nthwise_acib_result_copy_embedding(
    const nthwise_acib_result_t *res,
    int64_t *out_embedding
);

void nthwise_epid_pair_result_free(nthwise_epid_pair_result_t *res);
nthwise_status_t nthwise_epid_pair_result_summary(
    const nthwise_epid_pair_result_t *res,
    nthwise_epid_pair_summary_t *out
);
nthwise_status_t nthwise_epid_pair_result_copy_embedding(
    const nthwise_epid_pair_result_t *res,
    int64_t *out_embedding
);

void nthwise_epid_network_result_free(nthwise_epid_network_result_t *res);
size_t nthwise_epid_network_result_n_vars(const nthwise_epid_network_result_t *res);
nthwise_status_t nthwise_epid_network_result_copy(
    const nthwise_epid_network_result_t *res,
    double *out_redundant,
    double *out_unique_source,
    double *out_unique_remainder,
    double *out_synergistic,
    double *out_total_mi,
    double *out_share_redundant,
    double *out_share_unique_source,
    double *out_share_unique_remainder,
    double *out_share_synergistic,
    double *out_cmi,
    double *out_ncmi,
    int64_t *out_k_realized
);

nthwise_status_t nthwise_epid_acib_embedding(
    const int64_t *source,
    const int64_t *target,
    const int64_t *remainder,
    size_t n_rem,
    size_t n_samples,
    size_t k_max,
    size_t k_min,
    double alpha,
    double loss_tol,
    size_t max_iter,
    nthwise_acib_result_t **out_res
);
nthwise_status_t nthwise_epid_cap_cardinality(
    const int64_t *vals,
    size_t len,
    size_t max_card,
    int64_t *out_capped
);
nthwise_status_t nthwise_epid_pair(
    const int64_t *data,
    size_t n_vars,
    size_t n_samples,
    size_t source_idx,
    size_t target_idx,
    const size_t *remainder_idxs,
    size_t n_remainder,
    bool has_max_remainder_vars,
    size_t max_remainder_vars,
    const char *redundancy,
    size_t k_max,
    size_t k_min,
    double alpha,
    double loss_tol,
    size_t max_iter,
    bool has_max_cardinality,
    size_t max_cardinality,
    nthwise_epid_pair_result_t **out_res
);
nthwise_status_t nthwise_epid_network(
    const int64_t *data,
    size_t n_vars,
    size_t n_samples,
    bool has_max_remainder_vars,
    size_t max_remainder_vars,
    const char *redundancy,
    size_t k_max,
    size_t k_min,
    double alpha,
    double loss_tol,
    size_t max_iter,
    bool has_max_cardinality,
    size_t max_cardinality,
    nthwise_epid_network_result_t **out_res
);
nthwise_status_t nthwise_epid_amalgamate_pid(
    const nthwise_decomp_result_t *decomp,
    size_t focal_idx,
    nthwise_amalgamated_pid_t *out_res
);
nthwise_status_t nthwise_epid_amalgamate_pid_from_labels(
    const char *const *atom_labels,
    const double *values,
    size_t n_atoms,
    size_t focal_idx,
    nthwise_amalgamated_pid_t *out_res
);

#ifdef __cplusplus
}
#endif

#endif /* NTHWISE_H */
