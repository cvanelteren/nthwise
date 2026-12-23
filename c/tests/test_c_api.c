/*
 * Comprehensive C99 test suite for nthwise FFI bindings.
 * Compiled with -std=c99 -Wall -Wextra -Wpedantic -Werror.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nthwise.h"

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: %s (last_error='%s')\n", __FILE__,    \
                    __LINE__, #cond, nthwise_last_error());                    \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

#define CHECK_OK(expr)                                                         \
    do {                                                                       \
        nthwise_status_t _st = (expr);                                         \
        if (_st != NTHWISE_OK) {                                               \
            fprintf(stderr, "FAIL %s:%d: %s returned %d ('%s')\n", __FILE__,   \
                    __LINE__, #expr, (int)_st, nthwise_last_error());          \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                  \
    do {                                                                       \
        double _a = (a), _b = (b), _t = (tol);                                 \
        if (!(fabs(_a - _b) <= _t)) {                                          \
            fprintf(stderr, "FAIL %s:%d: |%.12g - %.12g| = %.12g > %.12g\n",   \
                    __FILE__, __LINE__, _a, _b, fabs(_a - _b), _t);            \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

static double lcg_uniform(uint64_t *state) {
    *state = (*state) * 6364136223846793005ULL + 1442695040888963407ULL;
    return ((double)((*state >> 11) & ((1ULL << 53) - 1))) / (double)(1ULL << 53);
}

static double lcg_normal(uint64_t *state) {
    double u1 = lcg_uniform(state);
    double u2 = lcg_uniform(state);
    if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

static void test_version_and_errors(void) {
    const char *ver = nthwise_version();
    CHECK(ver != NULL && strlen(ver) >= 5);

    nthwise_clear_error();
    CHECK(strlen(nthwise_last_error()) == 0);

    nthwise_lattice_t *lat = NULL;
    nthwise_status_t st = nthwise_lattice_single(99, &lat);
    CHECK(st == NTHWISE_ERR_INVALID_ARG);
    CHECK(lat == NULL);
    CHECK(strlen(nthwise_last_error()) > 0);

    st = nthwise_lattice_single(2, NULL);
    CHECK(st == NTHWISE_ERR_NULL_PTR);
    nthwise_clear_error();
}

static void test_lattices(void) {
    nthwise_lattice_t *l2 = NULL;
    CHECK_OK(nthwise_lattice_single(2, &l2));
    CHECK(nthwise_lattice_len(l2) == 4);
    CHECK(!nthwise_lattice_is_product(l2));

    /* Identify top and bottom nodes */
    size_t top = nthwise_lattice_top_idx(l2);
    size_t bot = nthwise_lattice_bottom_idx(l2);
    double ordered[4];
    for (size_t i = 0; i < 4; ++i) {
        if (i == top) ordered[i] = 3.0;
        else if (i == bot) ordered[i] = 1.0;
        else ordered[i] = 2.0;
    }
    double pi[4];
    CHECK_OK(nthwise_lattice_mobius_scalar(l2, ordered, 4, pi));
    CHECK_NEAR(pi[bot], 1.0, 1e-12);
    CHECK_NEAR(pi[top], 0.0, 1e-12);

    char label[64];
    size_t len = nthwise_lattice_atom_label(l2, top, label, sizeof(label));
    CHECK(len > 0 && strcmp(label, "((0, 1),)") == 0);

    nthwise_lattice_t *prod = NULL;
    CHECK_OK(nthwise_lattice_product(2, 2, &prod));
    CHECK(nthwise_lattice_len(prod) == 16);
    CHECK(nthwise_lattice_is_product(prod));

    nthwise_lattice_free(prod);
    nthwise_lattice_free(l2);
}

static void test_discrete(void) {
    /* XOR distribution: 4 states x 3 vars */
    const int64_t xor_states[12] = {
        0, 0, 0,
        0, 1, 1,
        1, 0, 1,
        1, 1, 0
    };
    const double xor_probs[4] = {0.25, 0.25, 0.25, 0.25};

    nthwise_discrete_dist_t *xor_dist = NULL;
    CHECK_OK(nthwise_discrete_dist_new(4, 3, xor_states, xor_probs, &xor_dist));
    CHECK(nthwise_discrete_dist_n_states(xor_dist) == 4);
    CHECK(nthwise_discrete_dist_n_vars(xor_dist) == 3);

    double h = 0.0;
    double local_h[4];
    CHECK_OK(nthwise_discrete_shannon_entropy(xor_dist, &h, local_h));
    CHECK_NEAR(h, 2.0, 1e-12);
    for (size_t i = 0; i < 4; ++i) CHECK_NEAR(local_h[i], 2.0, 1e-12);

    size_t x0[1] = {0}, x1[1] = {1}, x2[1] = {2};
    size_t x01[2] = {0, 1};
    double mi = 0.0, cmi = 0.0, tc = 0.0, dtc = 0.0, oinfo = 0.0, coinfo = 0.0;
    CHECK_OK(nthwise_discrete_mutual_information(xor_dist, x0, 1, x2, 1, &mi));
    CHECK_NEAR(mi, 0.0, 1e-12);
    CHECK_OK(nthwise_discrete_mutual_information(xor_dist, x01, 2, x2, 1, &mi));
    CHECK_NEAR(mi, 1.0, 1e-12);
    CHECK_OK(nthwise_discrete_conditional_mutual_information(xor_dist, x0, 1, x2, 1, x1, 1, &cmi));
    CHECK_NEAR(cmi, 1.0, 1e-12);
    CHECK_OK(nthwise_discrete_total_correlation(xor_dist, &tc, NULL));
    CHECK_NEAR(tc, 1.0, 1e-12);
    CHECK_OK(nthwise_discrete_dual_total_correlation(xor_dist, &dtc, NULL));
    CHECK_NEAR(dtc, 2.0, 1e-12);
    CHECK_OK(nthwise_discrete_o_information(xor_dist, &oinfo, NULL));
    CHECK_NEAR(oinfo, -1.0, 1e-12);
    CHECK_OK(nthwise_discrete_co_information(xor_dist, &coinfo, NULL));
    CHECK_NEAR(coinfo, -1.0, 1e-12);

    /* I_dep PID on XOR: pure 1 bit of synergy */
    nthwise_idep_result_t idep;
    CHECK_OK(nthwise_discrete_idep_pid(xor_dist, x0, 1, x1, 1, x2, 1, &idep));
    CHECK_NEAR(idep.syn, 1.0, 1e-9);
    CHECK_NEAR(idep.red, 0.0, 1e-9);
    CHECK_NEAR(idep.unq0, 0.0, 1e-9);
    CHECK_NEAR(idep.unq1, 0.0, 1e-9);

    /* Lattice PID on XOR (imin) */
    nthwise_decomp_result_t *pid = NULL;
    CHECK_OK(nthwise_discrete_pid(xor_dist, x01, 2, x2, 1, "imin", &pid));
    CHECK(nthwise_decomp_n_atoms(pid) == 4);
    CHECK(!nthwise_decomp_is_product(pid));
    double syn_val = 0.0;
    for (size_t i = 0; i < nthwise_decomp_n_atoms(pid); ++i) {
        char lbl[64];
        nthwise_decomp_atom_label(pid, i, lbl, sizeof(lbl));
        if (strcmp(lbl, "((0, 1),)") == 0) {
            syn_val = nthwise_decomp_atom_avg(pid, i);
        }
    }
    CHECK_NEAR(syn_val, 1.0, 1e-12);

    double rep_comp = 0.0;
    CHECK_OK(nthwise_decomp_representational_complexity(pid, false, &rep_comp));
    CHECK_NEAR(rep_comp, 2.0, 1e-12);

    /* Amalgamate PID */
    nthwise_amalgamated_pid_t amalg;
    CHECK_OK(nthwise_epid_amalgamate_pid(pid, 0, &amalg));
    CHECK_NEAR(amalg.synergistic, 1.0, 1e-12);
    nthwise_decomp_free(pid);

    /* Connected information: orders k = 2..=n_vars -> length n_vars - 1 = 2 */
    double ci[3] = {0};
    size_t ci_len = 0;
    CHECK_OK(nthwise_discrete_connected_information(xor_dist, false, 0, ci, &ci_len));
    CHECK(ci_len == 2);
    CHECK_NEAR(ci[0], 0.0, 1e-6);
    CHECK_NEAR(ci[1], 1.0, 1e-6);

    /* Lempel-Ziv */
    uint64_t seq[16] = {0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1};
    double lz = 0.0;
    CHECK_OK(nthwise_discrete_lz_complexity(seq, 16, &lz));
    CHECK(lz > 0.0 && isfinite(lz));

    /* Bias-corrected estimators on binary observations */
    int64_t obs[20];
    for (size_t i = 0; i < 20; ++i) obs[i] = (int64_t)(i % 2);
    double h_mm = 0.0, h_gr = 0.0, h_cs = 0.0;
    CHECK_OK(nthwise_discrete_miller_madow_entropy(obs, 1, 20, &h_mm));
    CHECK_OK(nthwise_discrete_grassberger_entropy(obs, 1, 20, &h_gr));
    CHECK_OK(nthwise_discrete_chao_shen_entropy(obs, 1, 20, &h_cs));
    CHECK(h_mm > 0.6 && h_gr > 0.6 && h_cs > 0.6);

    nthwise_discrete_dist_free(xor_dist);
}

static double sa_cb(const size_t *idxs, size_t n_idxs, void *user_data) {
    const double *cov = (const double *)user_data;
    double o = 0.0;
    if (nthwise_gaussian_o_information(cov, 4, idxs, n_idxs, &o) != NTHWISE_OK) {
        return NAN;
    }
    return -o;
}

static void test_gaussian(void) {
    /* Bivariate Gaussian with correlation rho = 0.6 */
    const double rho = 0.6;
    const double cov2[4] = {1.0, rho, rho, 1.0};
    size_t x0[1] = {0}, x1[1] = {1};
    double mi = 0.0;
    CHECK_OK(nthwise_gaussian_mutual_information(cov2, 2, x0, 1, x1, 1, &mi));
    CHECK_NEAR(mi, -0.5 * log(1.0 - rho * rho), 1e-12);

    double tc = 0.0;
    CHECK_OK(nthwise_gaussian_total_correlation(cov2, 2, NULL, 0, &tc));
    CHECK_NEAR(tc, mi, 1e-12);

    /* Equicorrelated 4-variable covariance (rho = 0.5) */
    double cov4[16];
    for (size_t i = 0; i < 4; ++i) {
        for (size_t j = 0; j < 4; ++j) {
            cov4[i * 4 + j] = (i == j) ? 1.0 : 0.5;
        }
    }
    double o4 = 0.0;
    CHECK_OK(nthwise_gaussian_o_information(cov4, 4, NULL, 0, &o4));
    CHECK(o4 > 0.0); /* equicorrelated Gaussian is redundancy-dominated */

    /* Gaussian PID (MMI) from covariance */
    size_t inp[2] = {0, 1}, tgt[1] = {2};
    nthwise_decomp_result_t *gpid = NULL;
    CHECK_OK(nthwise_gaussian_pid(inp, 2, tgt, 1, NULL, 4, 0, cov4, "mmi", &gpid));
    CHECK(nthwise_decomp_n_atoms(gpid) == 4);
    double sum_atoms = 0.0;
    for (size_t i = 0; i < 4; ++i) sum_atoms += nthwise_decomp_atom_avg(gpid, i);
    double joint_mi = 0.0;
    CHECK_OK(nthwise_gaussian_mutual_information(cov4, 4, inp, 2, tgt, 1, &joint_mi));
    CHECK_NEAR(sum_atoms, joint_mi, 1e-10);
    nthwise_decomp_free(gpid);

    /* Simulated annealing (builtin + callback) */
    nthwise_sa_result_t *sa = NULL;
    CHECK_OK(nthwise_gaussian_simulated_annealing(
        cov4, 4, "o_information", 3, 1.0, 0.9, 1e-2, 10, 5, 1e-4, 42, &sa));
    CHECK(nthwise_sa_result_set_len(sa) == 3);
    CHECK(isfinite(nthwise_sa_result_best_val(sa)));
    nthwise_sa_result_free(sa);

    nthwise_sa_result_t *sa2 = NULL;
    CHECK_OK(nthwise_gaussian_simulated_annealing_callback(
        cov4, 4, sa_cb, cov4, 3, 1.0, 0.9, 1e-2, 10, 5, 1e-4, 42, &sa2));
    CHECK(nthwise_sa_result_set_len(sa2) == 3);
    nthwise_sa_result_free(sa2);
}

static void test_knn_neural_mixed(void) {
    const size_t n = 250;
    uint64_t rng = 123456789ULL;
    double *data_vs = (double *)malloc(2 * n * sizeof(double));
    double *data_sv = (double *)malloc(2 * n * sizeof(double));
    int64_t *disc = (int64_t *)malloc(n * sizeof(int64_t));
    double *cont = (double *)malloc(n * sizeof(double));
    CHECK(data_vs && data_sv && disc && cont);

    for (size_t t = 0; t < n; ++t) {
        double x = lcg_normal(&rng);
        double y = 0.8 * x + 0.6 * lcg_normal(&rng);
        data_vs[t] = x;
        data_vs[n + t] = y;
        data_sv[2 * t] = x;
        data_sv[2 * t + 1] = y;
        int64_t b = (t % 2 == 0) ? 0 : 1;
        disc[t] = b;
        cont[t] = (b == 1 ? 2.5 : -2.5) + 0.5 * lcg_normal(&rng);
    }

    /* KNN MI */
    size_t x0[1] = {0}, x1[1] = {1};
    double knn_mi = 0.0;
    CHECK_OK(nthwise_knn_mutual_information(x0, 1, x1, 1, 5, data_vs, 2, n, 1, INFINITY, &knn_mi, NULL));
    CHECK(knn_mi > 0.2 && knn_mi < 0.9);

    /* Mixed MI: well-separated bimodal Gaussian around binary label -> close to ln(2) */
    double mixed_mi = 0.0;
    CHECK_OK(nthwise_mixed_mutual_information(disc, 1, cont, 1, n, "gaussian_mixture", 5, &mixed_mi, NULL));
    CHECK(mixed_mi > 0.60 && mixed_mi < 0.72);
    double mixed_mi_knn = 0.0;
    CHECK_OK(nthwise_mixed_mutual_information(disc, 1, cont, 1, n, "knn", 5, &mixed_mi_knn, NULL));
    CHECK(mixed_mi_knn > 0.50 && mixed_mi_knn < 0.80);

    /* Neural flow lifecycle */
    nthwise_flow_config_t fcfg = nthwise_flow_config_default();
    fcfg.num_layers = 2;
    fcfg.hidden_features = 16;
    fcfg.seed = 7;
    nthwise_train_config_t tcfg = nthwise_train_config_default();
    tcfg.num_epochs = 10;
    tcfg.batch_size = 64;
    tcfg.seed = 7;

    nthwise_flow_t *flow = NULL;
    CHECK_OK(nthwise_flow_new(2, 0, &fcfg, &flow));
    CHECK(nthwise_flow_dim(flow) == 2);
    CHECK(nthwise_flow_dim_context(flow) == 0);
    CHECK_OK(nthwise_flow_fit(flow, data_sv, n, NULL, &tcfg));
    double avg_h = 0.0;
    CHECK_OK(nthwise_flow_evaluate(flow, data_sv, n, NULL, &avg_h, NULL));
    CHECK(isfinite(avg_h));
    nthwise_flow_free(flow);

    free(data_vs);
    free(data_sv);
    free(disc);
    free(cont);
}

static void test_impact_and_epid(void) {
    /* Fit synthetic single-exponential decay curve */
    const double lags[6] = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0};
    double vals[6];
    for (size_t i = 0; i < 6; ++i) vals[i] = 0.2 + 0.8 * exp(-0.5 * lags[i]);

    nthwise_decay_fit_t *fit = NULL;
    CHECK_OK(nthwise_impact_fit_decay_curve(lags, vals, 6, "single_exp", "infinite", &fit));
    CHECK_NEAR(nthwise_decay_fit_asymptotic(fit), 0.2, 1e-3);
    CHECK_NEAR(nthwise_decay_fit_impact(fit), 1.6, 1e-2);
    nthwise_decay_fit_free(fit);

    /* ePID on a 3-variable discrete system (source0, source1, target = source0 ^ source1) */
    const size_t n = 400;
    int64_t *data = (int64_t *)malloc(3 * n * sizeof(int64_t));
    CHECK(data != NULL);
    for (size_t t = 0; t < n; ++t) {
        int64_t a = (int64_t)((t / 1) % 2);
        int64_t b = (int64_t)((t / 2) % 2);
        data[0 * n + t] = a;
        data[1 * n + t] = b;
        data[2 * n + t] = a ^ b;
    }

    nthwise_epid_pair_result_t *pair = NULL;
    CHECK_OK(nthwise_epid_pair(
        data, 3, n, 0, 2, NULL, 0, false, 0, "mmi", 8, 2, 0.5, 0.05, 40, false, 0, &pair));
    nthwise_epid_pair_summary_t summary;
    CHECK_OK(nthwise_epid_pair_result_summary(pair, &summary));
    CHECK_NEAR(summary.synergistic, 1.0, 1e-6);
    CHECK_NEAR(summary.redundant, 0.0, 1e-6);
    nthwise_epid_pair_result_free(pair);

    nthwise_epid_network_result_t *net = NULL;
    CHECK_OK(nthwise_epid_network(
        data, 3, n, false, 0, "mmi", 8, 2, 0.5, 0.05, 40, false, 0, &net));
    CHECK(nthwise_epid_network_result_n_vars(net) == 3);
    double syn_mat[9];
    CHECK_OK(nthwise_epid_network_result_copy(
        net, NULL, NULL, NULL, syn_mat, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL));
    CHECK_NEAR(syn_mat[0 * 3 + 2], 1.0, 1e-6);
    nthwise_epid_network_result_free(net);

    /* Label-based representational complexity & PID amalgamation */
    const char *atom_labels[4] = {"((0,), (1,))", "((0,),)", "((1,),)", "((0, 1),)"};
    const double atom_vals[4] = {0.0, 0.0, 0.0, 1.0};
    double rc_min = 0.0;
    CHECK_OK(nthwise_representational_complexity_from_labels(atom_labels, atom_vals, 4, false, &rc_min));
    CHECK_NEAR(rc_min, 2.0, 1e-12);
    nthwise_amalgamated_pid_t amalg;
    CHECK_OK(nthwise_epid_amalgamate_pid_from_labels(atom_labels, atom_vals, 4, 0, &amalg));
    CHECK_NEAR(amalg.synergistic, 1.0, 1e-12);
    CHECK_NEAR(amalg.redundant, 0.0, 1e-12);

    /* Discrete LZ higher-order wrappers */
    double lz_dtc = 0.0, lz_si = 0.0, lz_oi = 0.0;
    CHECK_OK(nthwise_discrete_lz_dual_total_correlation(data, 3, n, &lz_dtc));
    CHECK_OK(nthwise_discrete_lz_s_information(data, 3, n, &lz_si));
    CHECK_OK(nthwise_discrete_lz_o_information(data, 3, n, &lz_oi));
    CHECK(isfinite(lz_dtc) && isfinite(lz_si) && isfinite(lz_oi));

    /* Gaussian neg_o_information */
    double cov4[16];
    for (size_t i = 0; i < 4; ++i) {
        for (size_t j = 0; j < 4; ++j) {
            cov4[i * 4 + j] = (i == j) ? 1.0 : 0.5;
        }
    }
    double oi = 0.0, neg_oi = 0.0;
    CHECK_OK(nthwise_gaussian_o_information(cov4, 4, NULL, 0, &oi));
    CHECK_OK(nthwise_gaussian_neg_o_information(cov4, 4, NULL, 0, &neg_oi));
    CHECK_NEAR(neg_oi, -oi, 1e-12);

    /* KNN MI 1/2, TC 1/2, local_precompute_sources */
    const size_t n_knn = 80;
    double *kdata = (double *)malloc(2 * n_knn * sizeof(double));
    CHECK(kdata != NULL);
    for (size_t t = 0; t < n_knn; ++t) {
        double x = sin((double)t * 0.37) + 0.2 * cos((double)t * 1.13);
        double y = 0.7 * x + 0.3 * sin((double)t * 2.17);
        kdata[0 * n_knn + t] = x;
        kdata[1 * n_knn + t] = y;
    }
    size_t ix0 = 0, iy1 = 1;
    double mi1 = 0.0, mi2 = 0.0, tc1 = 0.0, tc2 = 0.0;
    CHECK_OK(nthwise_knn_mutual_information_1(&ix0, 1, &iy1, 1, 5, kdata, 2, n_knn, INFINITY, &mi1, NULL));
    CHECK_OK(nthwise_knn_mutual_information_2(&ix0, 1, &iy1, 1, 5, kdata, 2, n_knn, INFINITY, &mi2, NULL));
    CHECK_OK(nthwise_knn_total_correlation_1(kdata, 2, n_knn, 5, NULL, 0, &tc1, NULL));
    CHECK_OK(nthwise_knn_total_correlation_2(kdata, 2, n_knn, 5, NULL, 0, &tc2, NULL));
    CHECK(isfinite(mi1) && isfinite(mi2) && isfinite(tc1) && isfinite(tc2));
    double *pre = (double *)malloc(3 * n_knn * sizeof(double));
    CHECK(pre != NULL);
    CHECK_OK(nthwise_knn_local_precompute_sources(kdata, 2, n_knn, 5, INFINITY, pre));
    CHECK(isfinite(pre[0]) && isfinite(pre[2 * n_knn]));
    free(pre);
    free(kdata);

    /* Impact from conditional & discrete asymptotic */
    const size_t n_snaps = 2, n_lg = 4, n_nd = 2, n_st = 2;
    double conds[2 * 4 * 2 * 2];
    for (size_t s = 0; s < n_snaps; ++s) {
        for (size_t l = 0; l < n_lg; ++l) {
            double p0 = (s == 0) ? (0.9 - 0.1 * (double)l) : (0.1 + 0.1 * (double)l);
            for (size_t nd = 0; nd < n_nd; ++nd) {
                size_t base = ((s * n_lg + l) * n_nd + nd) * n_st;
                conds[base + 0] = p0;
                conds[base + 1] = 1.0 - p0;
            }
        }
    }
    double snap_p[2] = {0.5, 0.5};
    double px_out[4 * 2 * 2];
    nthwise_impact_result_t *cond_res = NULL;
    CHECK_OK(nthwise_impact_from_conditional(
        conds, snap_p, n_snaps, n_lg, n_nd, n_st, false, 0, NULL, "single_exp", "infinite", &cond_res, px_out));
    CHECK(nthwise_impact_result_n_nodes(cond_res) == 2);
    nthwise_impact_result_free(cond_res);

    size_t d_lags[4] = {0, 1, 2, 3};
    double d_asym[3];
    CHECK_OK(nthwise_impact_discrete_asymptotic(
        data, 3, n, d_lags, 4, NULL, 0, NULL, 0, "node_to_system", "single_exp", false, d_asym));
    CHECK(isfinite(d_asym[0]) && isfinite(d_asym[1]) && isfinite(d_asym[2]));

    free(data);
}

int main(void) {
    test_version_and_errors();
    test_lattices();
    test_discrete();
    test_gaussian();
    test_knn_neural_mixed();
    test_impact_and_epid();
    printf("All C99 API tests passed (nthwise %s).\n", nthwise_version());
    return 0;
}
