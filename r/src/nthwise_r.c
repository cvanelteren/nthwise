/*
 * R C99 FFI bindings for nthwise.
 * Copyright 2026 Casper van Elteren. Licensed under Apache-2.0.
 */

#define R_NO_REMAP
#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "nthwise.h"

/* =========================================================================
 * Helpers: error checking, layout conversion (R col-major <-> C row-major),
 * 1-based R indices <-> 0-based C indices, and opaque result extraction.
 * ========================================================================= */

static void check_status(nthwise_status_t st) {
    if (st != NTHWISE_OK) {
        Rf_error("nthwise error (%d): %s", (int)st, nthwise_last_error());
    }
}

static void *xmalloc(size_t n) {
    void *p = malloc(n == 0 ? 1 : n);
    if (!p) {
        Rf_error("nthwise: out of memory allocating %zu bytes", n);
    }
    return p;
}

static size_t *r_idx0(SEXP s, size_t *out_len) {
    if (s == R_NilValue) {
        *out_len = 0;
        return NULL;
    }
    SEXP si = PROTECT(Rf_coerceVector(s, INTSXP));
    R_xlen_t n = Rf_xlength(si);
    *out_len = (size_t)n;
    size_t *buf = (size_t *)xmalloc((size_t)n * sizeof(size_t));
    const int *p = INTEGER(si);
    for (R_xlen_t i = 0; i < n; ++i) {
        if (p[i] == NA_INTEGER || p[i] < 1) {
            free(buf);
            UNPROTECT(1);
            Rf_error("nthwise: R indices must be positive integers (>= 1)");
        }
        buf[i] = (size_t)(p[i] - 1);
    }
    UNPROTECT(1);
    return buf;
}

static size_t *r_usize_vec(SEXP s, size_t *out_len) {
    SEXP si = PROTECT(Rf_coerceVector(s, INTSXP));
    R_xlen_t n = Rf_xlength(si);
    *out_len = (size_t)n;
    size_t *buf = (size_t *)xmalloc((size_t)n * sizeof(size_t));
    const int *p = INTEGER(si);
    for (R_xlen_t i = 0; i < n; ++i) {
        if (p[i] == NA_INTEGER || p[i] < 0) {
            free(buf);
            UNPROTECT(1);
            Rf_error("nthwise: expected non-negative integer vector");
        }
        buf[i] = (size_t)p[i];
    }
    UNPROTECT(1);
    return buf;
}

static double *r_mat_to_rm_f64(SEXP m, size_t *out_nr, size_t *out_nc) {
    if (!Rf_isMatrix(m)) {
        Rf_error("nthwise: expected a numeric matrix");
    }
    SEXP md = PROTECT(Rf_coerceVector(m, REALSXP));
    size_t nr = (size_t)Rf_nrows(md);
    size_t nc = (size_t)Rf_ncols(md);
    double *buf = (double *)xmalloc(nr * nc * sizeof(double));
    const double *src = REAL(md);
    for (size_t i = 0; i < nr; ++i) {
        for (size_t j = 0; j < nc; ++j) {
            buf[i * nc + j] = src[j * nr + i];
        }
    }
    UNPROTECT(1);
    *out_nr = nr;
    *out_nc = nc;
    return buf;
}

static int64_t *r_mat_to_rm_i64(SEXP m, size_t *out_nr, size_t *out_nc) {
    if (!Rf_isMatrix(m)) {
        Rf_error("nthwise: expected an integer matrix");
    }
    SEXP mi = PROTECT(Rf_coerceVector(m, INTSXP));
    size_t nr = (size_t)Rf_nrows(mi);
    size_t nc = (size_t)Rf_ncols(mi);
    int64_t *buf = (int64_t *)xmalloc(nr * nc * sizeof(int64_t));
    const int *src = INTEGER(mi);
    for (size_t i = 0; i < nr; ++i) {
        for (size_t j = 0; j < nc; ++j) {
            buf[i * nc + j] = (int64_t)src[j * nr + i];
        }
    }
    UNPROTECT(1);
    *out_nr = nr;
    *out_nc = nc;
    return buf;
}

static SEXP rm_to_r_mat_f64(const double *buf, size_t nr, size_t nc) {
    SEXP out = PROTECT(Rf_allocMatrix(REALSXP, (int)nr, (int)nc));
    double *dst = REAL(out);
    for (size_t i = 0; i < nr; ++i) {
        for (size_t j = 0; j < nc; ++j) {
            dst[j * nr + i] = buf[i * nc + j];
        }
    }
    UNPROTECT(1);
    return out;
}

static SEXP rm_to_r_mat_i32(const int64_t *buf, size_t nr, size_t nc) {
    SEXP out = PROTECT(Rf_allocMatrix(INTSXP, (int)nr, (int)nc));
    int *dst = INTEGER(out);
    for (size_t i = 0; i < nr; ++i) {
        for (size_t j = 0; j < nc; ++j) {
            dst[j * nr + i] = (int)buf[i * nc + j];
        }
    }
    UNPROTECT(1);
    return out;
}

static SEXP make_named_list(int n, const char **names, SEXP *vals) {
    SEXP lst = PROTECT(Rf_allocVector(VECSXP, n));
    SEXP nms = PROTECT(Rf_allocVector(STRSXP, n));
    for (int i = 0; i < n; ++i) {
        SET_VECTOR_ELT(lst, i, vals[i]);
        SET_STRING_ELT(nms, i, Rf_mkChar(names[i]));
    }
    Rf_setAttrib(lst, R_NamesSymbol, nms);
    UNPROTECT(2);
    return lst;
}

static SEXP idep_to_r(nthwise_idep_result_t r) {
    const char *names[4] = {"unq0", "unq1", "red", "syn"};
    SEXP vals[4];
    vals[0] = PROTECT(Rf_ScalarReal(r.unq0));
    vals[1] = PROTECT(Rf_ScalarReal(r.unq1));
    vals[2] = PROTECT(Rf_ScalarReal(r.red));
    vals[3] = PROTECT(Rf_ScalarReal(r.syn));
    SEXP out = make_named_list(4, names, vals);
    UNPROTECT(4);
    return out;
}

static SEXP extract_decomp_and_free(nthwise_decomp_result_t *res) {
    size_t n_atoms = nthwise_decomp_n_atoms(res);
    SEXP avg = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)n_atoms));
    SEXP names = PROTECT(Rf_allocVector(STRSXP, (R_xlen_t)n_atoms));
    nthwise_status_t st = nthwise_decomp_copy_avg(res, REAL(avg));
    if (st != NTHWISE_OK) {
        nthwise_decomp_free(res);
        UNPROTECT(2);
        check_status(st);
    }
    for (size_t i = 0; i < n_atoms; ++i) {
        size_t len = nthwise_decomp_atom_label(res, i, NULL, 0);
        char *buf = (char *)xmalloc(len + 1);
        nthwise_decomp_atom_label(res, i, buf, len + 1);
        SET_STRING_ELT(names, (R_xlen_t)i, Rf_mkChar(buf));
        free(buf);
    }
    Rf_setAttrib(avg, R_NamesSymbol, names);
    nthwise_decomp_free(res);
    UNPROTECT(2);
    return avg;
}

static SEXP extract_impact_and_free(nthwise_impact_result_t *res) {
    size_t nn = nthwise_impact_result_n_nodes(res);
    size_t nl = nthwise_impact_result_n_lags(res);
    SEXP s_imp = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)nn));
    SEXP s_asym = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)nn));
    SEXP s_roles = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)nn));
    SEXP s_mse = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)nn));
    SEXP s_lags = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)nl));
    double *mi_rm = (double *)xmalloc(nn * nl * sizeof(double));
    double *fit_rm = (double *)xmalloc(nn * nl * sizeof(double));
    nthwise_status_t st = nthwise_impact_result_copy(
        res, REAL(s_imp), REAL(s_asym), REAL(s_roles), mi_rm, fit_rm, REAL(s_mse), REAL(s_lags));
    nthwise_impact_result_free(res);
    if (st != NTHWISE_OK) {
        free(mi_rm);
        free(fit_rm);
        UNPROTECT(5);
        check_status(st);
    }
    SEXP s_mi = PROTECT(rm_to_r_mat_f64(mi_rm, nn, nl));
    SEXP s_fit = PROTECT(rm_to_r_mat_f64(fit_rm, nn, nl));
    free(mi_rm);
    free(fit_rm);

    const char *names[7] = {
        "impact", "asymptotic", "roles", "mi_curves", "fitted_curves", "mse", "lags"
    };
    SEXP vals[7] = {s_imp, s_asym, s_roles, s_mi, s_fit, s_mse, s_lags};
    SEXP out = make_named_list(7, names, vals);
    UNPROTECT(7);
    return out;
}

/* =========================================================================
 * External pointer finalizers
 * ========================================================================= */

static void discrete_dist_finalizer(SEXP ptr) {
    nthwise_discrete_dist_t *d = (nthwise_discrete_dist_t *)R_ExternalPtrAddr(ptr);
    if (d) {
        nthwise_discrete_dist_free(d);
        R_ClearExternalPtr(ptr);
    }
}

static nthwise_discrete_dist_t *get_dist_ptr(SEXP s) {
    if (TYPEOF(s) != EXTPTRSXP) {
        Rf_error("nthwise: expected a discrete_dist handle");
    }
    nthwise_discrete_dist_t *d = (nthwise_discrete_dist_t *)R_ExternalPtrAddr(s);
    if (!d) {
        Rf_error("nthwise: discrete_dist handle is NULL/freed");
    }
    return d;
}

static void lattice_finalizer(SEXP ptr) {
    nthwise_lattice_t *l = (nthwise_lattice_t *)R_ExternalPtrAddr(ptr);
    if (l) {
        nthwise_lattice_free(l);
        R_ClearExternalPtr(ptr);
    }
}

static nthwise_lattice_t *get_lattice_ptr(SEXP s) {
    if (TYPEOF(s) != EXTPTRSXP) {
        Rf_error("nthwise: expected a lattice handle");
    }
    nthwise_lattice_t *l = (nthwise_lattice_t *)R_ExternalPtrAddr(s);
    if (!l) {
        Rf_error("nthwise: lattice handle is NULL/freed");
    }
    return l;
}

static void flow_finalizer(SEXP ptr) {
    nthwise_flow_t *f = (nthwise_flow_t *)R_ExternalPtrAddr(ptr);
    if (f) {
        nthwise_flow_free(f);
        R_ClearExternalPtr(ptr);
    }
}

static nthwise_flow_t *get_flow_ptr(SEXP s) {
    if (TYPEOF(s) != EXTPTRSXP) {
        Rf_error("nthwise: expected a normalizing_flow handle");
    }
    nthwise_flow_t *f = (nthwise_flow_t *)R_ExternalPtrAddr(s);
    if (!f) {
        Rf_error("nthwise: normalizing_flow handle is NULL/freed");
    }
    return f;
}

static nthwise_flow_config_t parse_flow_cfg(SEXP num_layers, SEXP hidden, SEXP seed) {
    nthwise_flow_config_t cfg = nthwise_flow_config_default();
    cfg.num_layers = (size_t)Rf_asInteger(num_layers);
    cfg.hidden_features = (size_t)Rf_asInteger(hidden);
    cfg.seed = (uint64_t)Rf_asInteger(seed);
    return cfg;
}

static nthwise_train_config_t parse_train_cfg(SEXP batch_size, SEXP lr, SEXP epochs, SEXP seed) {
    nthwise_train_config_t cfg = nthwise_train_config_default();
    cfg.batch_size = (size_t)Rf_asInteger(batch_size);
    cfg.lr = Rf_asReal(lr);
    cfg.num_epochs = (size_t)Rf_asInteger(epochs);
    cfg.seed = (uint64_t)Rf_asInteger(seed);
    return cfg;
}

/* =========================================================================
 * Version & Lattices
 * ========================================================================= */

SEXP r_nthwise_version(void) {
    return Rf_mkString(nthwise_version());
}

SEXP r_lattice_single(SEXP s_num_inputs) {
    nthwise_lattice_t *lat = NULL;
    check_status(nthwise_lattice_single((size_t)Rf_asInteger(s_num_inputs), &lat));
    SEXP ptr = PROTECT(R_MakeExternalPtr(lat, R_NilValue, R_NilValue));
    R_RegisterCFinalizerEx(ptr, lattice_finalizer, TRUE);
    SEXP len = PROTECT(Rf_ScalarInteger((int)nthwise_lattice_len(lat)));
    SEXP top = PROTECT(Rf_ScalarInteger((int)nthwise_lattice_top_idx(lat) + 1));
    SEXP bot = PROTECT(Rf_ScalarInteger((int)nthwise_lattice_bottom_idx(lat) + 1));
    const char *names[4] = {"ptr", "length", "top_idx", "bottom_idx"};
    SEXP vals[4] = {ptr, len, top, bot};
    SEXP out = make_named_list(4, names, vals);
    UNPROTECT(4);
    return out;
}

SEXP r_lattice_product(SEXP s_ni, SEXP s_nt) {
    nthwise_lattice_t *lat = NULL;
    check_status(nthwise_lattice_product((size_t)Rf_asInteger(s_ni), (size_t)Rf_asInteger(s_nt), &lat));
    SEXP ptr = PROTECT(R_MakeExternalPtr(lat, R_NilValue, R_NilValue));
    R_RegisterCFinalizerEx(ptr, lattice_finalizer, TRUE);
    SEXP len = PROTECT(Rf_ScalarInteger((int)nthwise_lattice_len(lat)));
    SEXP top = PROTECT(Rf_ScalarInteger((int)nthwise_lattice_top_idx(lat) + 1));
    SEXP bot = PROTECT(Rf_ScalarInteger((int)nthwise_lattice_bottom_idx(lat) + 1));
    const char *names[4] = {"ptr", "length", "top_idx", "bottom_idx"};
    SEXP vals[4] = {ptr, len, top, bot};
    SEXP out = make_named_list(4, names, vals);
    UNPROTECT(4);
    return out;
}

SEXP r_lattice_mobius(SEXP s_ptr, SEXP s_totals) {
    nthwise_lattice_t *lat = get_lattice_ptr(s_ptr);
    SEXP tv = PROTECT(Rf_coerceVector(s_totals, REALSXP));
    size_t n = (size_t)Rf_xlength(tv);
    SEXP out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)n));
    nthwise_status_t st = nthwise_lattice_mobius_scalar(lat, REAL(tv), n, REAL(out));
    UNPROTECT(2);
    check_status(st);
    return out;
}

/* =========================================================================
 * Discrete
 * ========================================================================= */

SEXP r_discrete_dist_new(SEXP s_states, SEXP s_probs) {
    size_t ns = 0, nv = 0;
    int64_t *st_rm = r_mat_to_rm_i64(s_states, &ns, &nv);
    SEXP pr = PROTECT(Rf_coerceVector(s_probs, REALSXP));
    if ((size_t)Rf_xlength(pr) != ns) {
        free(st_rm);
        UNPROTECT(1);
        Rf_error("nthwise: nrow(states) must equal length(probs)");
    }
    nthwise_discrete_dist_t *dist = NULL;
    nthwise_status_t st = nthwise_discrete_dist_new(ns, nv, st_rm, REAL(pr), &dist);
    free(st_rm);
    UNPROTECT(1);
    check_status(st);
    SEXP ptr = PROTECT(R_MakeExternalPtr(dist, R_NilValue, R_NilValue));
    R_RegisterCFinalizerEx(ptr, discrete_dist_finalizer, TRUE);
    UNPROTECT(1);
    return ptr;
}

SEXP r_discrete_construct_joint(SEXP s_data) {
    size_t nv = 0, ns = 0;
    int64_t *rm = r_mat_to_rm_i64(s_data, &nv, &ns);
    nthwise_discrete_dist_t *dist = NULL;
    nthwise_status_t st = nthwise_discrete_construct_joint_dist(rm, nv, ns, &dist);
    free(rm);
    check_status(st);
    SEXP ptr = PROTECT(R_MakeExternalPtr(dist, R_NilValue, R_NilValue));
    R_RegisterCFinalizerEx(ptr, discrete_dist_finalizer, TRUE);
    UNPROTECT(1);
    return ptr;
}

static SEXP discrete_unary_dist(
    SEXP s_dist,
    nthwise_status_t (*fn)(const nthwise_discrete_dist_t *, double *, double *)
) {
    nthwise_discrete_dist_t *d = get_dist_ptr(s_dist);
    size_t ns = nthwise_discrete_dist_n_states(d);
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns));
    nthwise_status_t st = fn(d, &avg, REAL(loc));
    if (st != NTHWISE_OK) {
        UNPROTECT(1);
        check_status(st);
    }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_discrete_shannon_entropy(SEXP d) { return discrete_unary_dist(d, nthwise_discrete_shannon_entropy); }
SEXP r_discrete_total_correlation(SEXP d) { return discrete_unary_dist(d, nthwise_discrete_total_correlation); }
SEXP r_discrete_s_information(SEXP d) { return discrete_unary_dist(d, nthwise_discrete_s_information); }
SEXP r_discrete_dual_total_correlation(SEXP d) { return discrete_unary_dist(d, nthwise_discrete_dual_total_correlation); }
SEXP r_discrete_o_information(SEXP d) { return discrete_unary_dist(d, nthwise_discrete_o_information); }
SEXP r_discrete_description_complexity(SEXP d) { return discrete_unary_dist(d, nthwise_discrete_description_complexity); }
SEXP r_discrete_co_information(SEXP d) { return discrete_unary_dist(d, nthwise_discrete_co_information); }

SEXP r_discrete_delta_k(SEXP s_k, SEXP s_dist) {
    nthwise_discrete_dist_t *d = get_dist_ptr(s_dist);
    size_t ns = nthwise_discrete_dist_n_states(d);
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns));
    nthwise_status_t st = nthwise_discrete_delta_k(d, (int64_t)Rf_asInteger(s_k), &avg, REAL(loc));
    if (st != NTHWISE_OK) {
        UNPROTECT(1);
        check_status(st);
    }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_discrete_conditional_entropy(SEXP s_x, SEXP s_y, SEXP s_dist) {
    nthwise_discrete_dist_t *d = get_dist_ptr(s_dist);
    size_t nx = 0, ny = 0;
    size_t *ix = r_idx0(s_x, &nx);
    size_t *iy = r_idx0(s_y, &ny);
    double avg = 0.0;
    nthwise_status_t st = nthwise_discrete_conditional_entropy(d, ix, nx, iy, ny, &avg);
    free(ix);
    free(iy);
    check_status(st);
    return Rf_ScalarReal(avg);
}

SEXP r_discrete_mutual_information(SEXP s_x, SEXP s_y, SEXP s_dist) {
    nthwise_discrete_dist_t *d = get_dist_ptr(s_dist);
    size_t nx = 0, ny = 0;
    size_t *ix = r_idx0(s_x, &nx);
    size_t *iy = r_idx0(s_y, &ny);
    double avg = 0.0;
    nthwise_status_t st = nthwise_discrete_mutual_information(d, ix, nx, iy, ny, &avg);
    free(ix);
    free(iy);
    check_status(st);
    return Rf_ScalarReal(avg);
}

SEXP r_discrete_conditional_mutual_information(SEXP s_x, SEXP s_y, SEXP s_z, SEXP s_dist) {
    nthwise_discrete_dist_t *d = get_dist_ptr(s_dist);
    size_t nx = 0, ny = 0, nz = 0;
    size_t *ix = r_idx0(s_x, &nx);
    size_t *iy = r_idx0(s_y, &ny);
    size_t *iz = r_idx0(s_z, &nz);
    double avg = 0.0;
    nthwise_status_t st = nthwise_discrete_conditional_mutual_information(d, ix, nx, iy, ny, iz, nz, &avg);
    free(ix);
    free(iy);
    free(iz);
    check_status(st);
    return Rf_ScalarReal(avg);
}

SEXP r_discrete_kl_divergence(SEXP s_post, SEXP s_prior) {
    nthwise_discrete_dist_t *p = get_dist_ptr(s_post);
    nthwise_discrete_dist_t *q = get_dist_ptr(s_prior);
    size_t ns = nthwise_discrete_dist_n_states(p);
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns));
    nthwise_status_t st = nthwise_discrete_kl_divergence(p, q, &avg, REAL(loc));
    if (st != NTHWISE_OK) {
        UNPROTECT(1);
        check_status(st);
    }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_discrete_tse_complexity(SEXP s_dist, SEXP s_ns, SEXP s_seed) {
    nthwise_discrete_dist_t *d = get_dist_ptr(s_dist);
    double val = 0.0;
    check_status(nthwise_discrete_tse_complexity(
        d, (size_t)Rf_asInteger(s_ns), (uint64_t)Rf_asInteger(s_seed), &val));
    return Rf_ScalarReal(val);
}

SEXP r_discrete_connected_information(SEXP s_dist, SEXP s_max_order) {
    nthwise_discrete_dist_t *d = get_dist_ptr(s_dist);
    bool has_mo = (s_max_order != R_NilValue);
    size_t mo = has_mo ? (size_t)Rf_asInteger(s_max_order) : nthwise_discrete_dist_n_vars(d);
    size_t cap = mo > 0 ? mo - 1 : 0;
    double *buf = (double *)xmalloc(cap * sizeof(double));
    size_t out_len = 0;
    nthwise_status_t st = nthwise_discrete_connected_information(d, has_mo, mo, buf, &out_len);
    if (st != NTHWISE_OK) {
        free(buf);
        check_status(st);
    }
    SEXP out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)out_len));
    if (out_len > 0) memcpy(REAL(out), buf, out_len * sizeof(double));
    free(buf);
    UNPROTECT(1);
    return out;
}

SEXP r_discrete_ped(SEXP s_dist, SEXP s_rf) {
    nthwise_discrete_dist_t *d = get_dist_ptr(s_dist);
    nthwise_decomp_result_t *res = NULL;
    check_status(nthwise_discrete_ped(d, CHAR(STRING_ELT(s_rf, 0)), &res));
    return extract_decomp_and_free(res);
}

SEXP r_discrete_pid(SEXP s_inp, SEXP s_tgt, SEXP s_dist, SEXP s_rf) {
    nthwise_discrete_dist_t *d = get_dist_ptr(s_dist);
    size_t ni = 0, nt = 0;
    size_t *inp = r_idx0(s_inp, &ni);
    size_t *tgt = r_idx0(s_tgt, &nt);
    nthwise_decomp_result_t *res = NULL;
    nthwise_status_t st = nthwise_discrete_pid(d, inp, ni, tgt, nt, CHAR(STRING_ELT(s_rf, 0)), &res);
    free(inp);
    free(tgt);
    check_status(st);
    return extract_decomp_and_free(res);
}

SEXP r_discrete_phiid(SEXP s_inp, SEXP s_tgt, SEXP s_dist, SEXP s_rf) {
    nthwise_discrete_dist_t *d = get_dist_ptr(s_dist);
    size_t ni = 0, nt = 0;
    size_t *inp = r_idx0(s_inp, &ni);
    size_t *tgt = r_idx0(s_tgt, &nt);
    nthwise_decomp_result_t *res = NULL;
    nthwise_status_t st = nthwise_discrete_phiid(d, inp, ni, tgt, nt, CHAR(STRING_ELT(s_rf, 0)), &res);
    free(inp);
    free(tgt);
    check_status(st);
    return extract_decomp_and_free(res);
}

SEXP r_discrete_gid(SEXP s_post, SEXP s_prior, SEXP s_rf) {
    nthwise_discrete_dist_t *p = get_dist_ptr(s_post);
    nthwise_discrete_dist_t *q = get_dist_ptr(s_prior);
    nthwise_decomp_result_t *res = NULL;
    check_status(nthwise_discrete_gid(p, q, CHAR(STRING_ELT(s_rf, 0)), &res));
    return extract_decomp_and_free(res);
}

SEXP r_discrete_idep_pid(SEXP s_i0, SEXP s_i1, SEXP s_tgt, SEXP s_dist) {
    nthwise_discrete_dist_t *d = get_dist_ptr(s_dist);
    size_t n0 = 0, n1 = 0, nt = 0;
    size_t *i0 = r_idx0(s_i0, &n0);
    size_t *i1 = r_idx0(s_i1, &n1);
    size_t *tgt = r_idx0(s_tgt, &nt);
    nthwise_idep_result_t res;
    nthwise_status_t st = nthwise_discrete_idep_pid(d, i0, n0, i1, n1, tgt, nt, &res);
    free(i0);
    free(i1);
    free(tgt);
    check_status(st);
    return idep_to_r(res);
}

SEXP r_discrete_lz_complexity(SEXP s_seq) {
    SEXP si = PROTECT(Rf_coerceVector(s_seq, INTSXP));
    size_t n = (size_t)Rf_xlength(si);
    uint64_t *buf = (uint64_t *)xmalloc(n * sizeof(uint64_t));
    const int *p = INTEGER(si);
    for (size_t i = 0; i < n; ++i) buf[i] = (uint64_t)p[i];
    double val = 0.0;
    nthwise_status_t st = nthwise_discrete_lz_complexity(buf, n, &val);
    free(buf);
    UNPROTECT(1);
    check_status(st);
    return Rf_ScalarReal(val);
}

SEXP r_discrete_lz_mi(SEXP s_x, SEXP s_y) {
    SEXP sx = PROTECT(Rf_coerceVector(s_x, INTSXP));
    SEXP sy = PROTECT(Rf_coerceVector(s_y, INTSXP));
    size_t n = (size_t)Rf_xlength(sx);
    if ((size_t)Rf_xlength(sy) != n) {
        UNPROTECT(2);
        Rf_error("nthwise: x and y must have identical length");
    }
    uint64_t *bx = (uint64_t *)xmalloc(n * sizeof(uint64_t));
    uint64_t *by = (uint64_t *)xmalloc(n * sizeof(uint64_t));
    const int *px = INTEGER(sx), *py = INTEGER(sy);
    for (size_t i = 0; i < n; ++i) {
        bx[i] = (uint64_t)px[i];
        by[i] = (uint64_t)py[i];
    }
    double val = 0.0;
    nthwise_status_t st = nthwise_discrete_lz_mutual_information(bx, by, n, &val);
    free(bx);
    free(by);
    UNPROTECT(2);
    check_status(st);
    return Rf_ScalarReal(val);
}

static SEXP discrete_bias_ent(
    SEXP s_data,
    nthwise_status_t (*fn)(const int64_t *, size_t, size_t, double *)
) {
    size_t nv = 0, ns = 0;
    int64_t *rm = r_mat_to_rm_i64(s_data, &nv, &ns);
    double val = 0.0;
    nthwise_status_t st = fn(rm, nv, ns, &val);
    free(rm);
    check_status(st);
    return Rf_ScalarReal(val);
}

SEXP r_discrete_miller_madow(SEXP d) { return discrete_bias_ent(d, nthwise_discrete_miller_madow_entropy); }
SEXP r_discrete_grassberger(SEXP d) { return discrete_bias_ent(d, nthwise_discrete_grassberger_entropy); }
SEXP r_discrete_chao_shen(SEXP d) { return discrete_bias_ent(d, nthwise_discrete_chao_shen_entropy); }

SEXP r_discrete_panzeri_treves_mi(SEXP s_x, SEXP s_y, SEXP s_data) {
    size_t nv = 0, ns = 0, nx = 0, ny = 0;
    int64_t *rm = r_mat_to_rm_i64(s_data, &nv, &ns);
    size_t *ix = r_idx0(s_x, &nx);
    size_t *iy = r_idx0(s_y, &ny);
    double val = 0.0;
    nthwise_status_t st = nthwise_discrete_panzeri_treves_mi(rm, nv, ns, ix, nx, iy, ny, &val);
    free(rm);
    free(ix);
    free(iy);
    check_status(st);
    return Rf_ScalarReal(val);
}

/* =========================================================================
 * Gaussian
 * ========================================================================= */

SEXP r_gaussian_estimate_cov(SEXP s_data) {
    size_t nv = 0, ns = 0;
    double *rm = r_mat_to_rm_f64(s_data, &nv, &ns);
    double *out_rm = (double *)xmalloc(nv * nv * sizeof(double));
    nthwise_status_t st = nthwise_gaussian_estimate_covariance(rm, nv, ns, out_rm);
    free(rm);
    if (st != NTHWISE_OK) {
        free(out_rm);
        check_status(st);
    }
    SEXP out = rm_to_r_mat_f64(out_rm, nv, nv);
    free(out_rm);
    return out;
}

SEXP r_gaussian_cov_to_corr(SEXP s_cov) {
    size_t nr = 0, nc = 0;
    double *rm = r_mat_to_rm_f64(s_cov, &nr, &nc);
    if (nr != nc) { free(rm); Rf_error("cov must be square"); }
    double *out_rm = (double *)xmalloc(nr * nr * sizeof(double));
    nthwise_status_t st = nthwise_gaussian_covariance_to_correlation(rm, nr, out_rm);
    free(rm);
    if (st != NTHWISE_OK) { free(out_rm); check_status(st); }
    SEXP out = rm_to_r_mat_f64(out_rm, nr, nr);
    free(out_rm);
    return out;
}

SEXP r_gaussian_corr_to_mi(SEXP s_cov) {
    size_t nr = 0, nc = 0;
    double *rm = r_mat_to_rm_f64(s_cov, &nr, &nc);
    if (nr != nc) { free(rm); Rf_error("cov must be square"); }
    double *out_rm = (double *)xmalloc(nr * nr * sizeof(double));
    nthwise_status_t st = nthwise_gaussian_correlation_to_mi(rm, nr, out_rm);
    free(rm);
    if (st != NTHWISE_OK) { free(out_rm); check_status(st); }
    SEXP out = rm_to_r_mat_f64(out_rm, nr, nr);
    free(out_rm);
    return out;
}

SEXP r_gaussian_copula(SEXP s_data) {
    size_t nv = 0, ns = 0;
    double *rm = r_mat_to_rm_f64(s_data, &nv, &ns);
    double *z = (double *)xmalloc(nv * ns * sizeof(double));
    double *r = (double *)xmalloc(nv * ns * sizeof(double));
    nthwise_status_t st = nthwise_gaussian_copula_transform(rm, nv, ns, z, r);
    free(rm);
    if (st != NTHWISE_OK) { free(z); free(r); check_status(st); }
    SEXP sz = PROTECT(rm_to_r_mat_f64(z, nv, ns));
    SEXP sr = PROTECT(rm_to_r_mat_f64(r, nv, ns));
    free(z);
    free(r);
    const char *names[2] = {"z", "ranks"};
    SEXP vals[2] = {sz, sr};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

static SEXP gauss_cov_scalar(
    SEXP s_cov,
    SEXP s_idxs,
    nthwise_status_t (*fn)(const double *, size_t, const size_t *, size_t, double *)
) {
    size_t nr = 0, nc = 0, ni = 0;
    double *rm = r_mat_to_rm_f64(s_cov, &nr, &nc);
    if (nr != nc) { free(rm); Rf_error("cov must be square"); }
    size_t *id = r_idx0(s_idxs, &ni);
    double val = 0.0;
    nthwise_status_t st = fn(rm, nr, id, ni, &val);
    free(rm);
    free(id);
    check_status(st);
    return Rf_ScalarReal(val);
}

SEXP r_gaussian_diff_ent(SEXP c, SEXP i) { return gauss_cov_scalar(c, i, nthwise_gaussian_differential_entropy); }
SEXP r_gaussian_tc(SEXP c, SEXP i) { return gauss_cov_scalar(c, i, nthwise_gaussian_total_correlation); }
SEXP r_gaussian_sinfo(SEXP c, SEXP i) { return gauss_cov_scalar(c, i, nthwise_gaussian_s_information); }
SEXP r_gaussian_dtc(SEXP c, SEXP i) { return gauss_cov_scalar(c, i, nthwise_gaussian_dual_total_correlation); }
SEXP r_gaussian_oinfo(SEXP c, SEXP i) { return gauss_cov_scalar(c, i, nthwise_gaussian_o_information); }
SEXP r_gaussian_desc(SEXP c, SEXP i) { return gauss_cov_scalar(c, i, nthwise_gaussian_description_complexity); }
SEXP r_gaussian_coinfo(SEXP c, SEXP i) { return gauss_cov_scalar(c, i, nthwise_gaussian_co_information); }

SEXP r_gaussian_local_diff_ent(SEXP s_data, SEXP s_cov, SEXP s_idxs) {
    size_t nv = 0, ns = 0, ni = 0, cr = 0, cc = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    double *cb = (s_cov == R_NilValue) ? NULL : r_mat_to_rm_f64(s_cov, &cr, &cc);
    size_t *id = r_idx0(s_idxs, &ni);
    SEXP out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns));
    nthwise_status_t st = nthwise_gaussian_local_differential_entropy(db, nv, ns, cb, id, ni, REAL(out));
    free(db); free(cb); free(id);
    UNPROTECT(1);
    check_status(st);
    return out;
}

SEXP r_gaussian_delta_k(SEXP s_k, SEXP s_cov, SEXP s_idxs) {
    size_t nr = 0, nc = 0, ni = 0;
    double *rm = r_mat_to_rm_f64(s_cov, &nr, &nc);
    if (nr != nc) { free(rm); Rf_error("cov must be square"); }
    size_t *id = r_idx0(s_idxs, &ni);
    double val = 0.0;
    nthwise_status_t st = nthwise_gaussian_delta_k((int64_t)Rf_asInteger(s_k), rm, nr, id, ni, &val);
    free(rm); free(id);
    check_status(st);
    return Rf_ScalarReal(val);
}

SEXP r_gaussian_cond_ent(SEXP s_x, SEXP s_y, SEXP s_cov) {
    size_t nr = 0, nc = 0, nx = 0, ny = 0;
    double *rm = r_mat_to_rm_f64(s_cov, &nr, &nc);
    size_t *ix = r_idx0(s_x, &nx);
    size_t *iy = r_idx0(s_y, &ny);
    double val = 0.0;
    nthwise_status_t st = nthwise_gaussian_conditional_entropy(rm, nr, ix, nx, iy, ny, &val);
    free(rm); free(ix); free(iy);
    check_status(st);
    return Rf_ScalarReal(val);
}

SEXP r_gaussian_mi(SEXP s_x, SEXP s_y, SEXP s_cov) {
    size_t nr = 0, nc = 0, nx = 0, ny = 0;
    double *rm = r_mat_to_rm_f64(s_cov, &nr, &nc);
    size_t *ix = r_idx0(s_x, &nx);
    size_t *iy = r_idx0(s_y, &ny);
    double val = 0.0;
    nthwise_status_t st = nthwise_gaussian_mutual_information(rm, nr, ix, nx, iy, ny, &val);
    free(rm); free(ix); free(iy);
    check_status(st);
    return Rf_ScalarReal(val);
}

SEXP r_gaussian_cmi(SEXP s_x, SEXP s_y, SEXP s_z, SEXP s_cov) {
    size_t nr = 0, nc = 0, nx = 0, ny = 0, nz = 0;
    double *rm = r_mat_to_rm_f64(s_cov, &nr, &nc);
    size_t *ix = r_idx0(s_x, &nx);
    size_t *iy = r_idx0(s_y, &ny);
    size_t *iz = r_idx0(s_z, &nz);
    double val = 0.0;
    nthwise_status_t st = nthwise_gaussian_conditional_mutual_information(rm, nr, ix, nx, iy, ny, iz, nz, &val);
    free(rm); free(ix); free(iy); free(iz);
    check_status(st);
    return Rf_ScalarReal(val);
}

SEXP r_gaussian_kl(SEXP s_cp, SEXP s_cq, SEXP s_mp, SEXP s_mq) {
    size_t nr = 0, nc = 0, qr = 0, qc = 0;
    double *cp = r_mat_to_rm_f64(s_cp, &nr, &nc);
    double *cq = r_mat_to_rm_f64(s_cq, &qr, &qc);
    SEXP mp = (s_mp == R_NilValue) ? R_NilValue : PROTECT(Rf_coerceVector(s_mp, REALSXP));
    SEXP mq = (s_mq == R_NilValue) ? R_NilValue : PROTECT(Rf_coerceVector(s_mq, REALSXP));
    double val = 0.0;
    nthwise_status_t st = nthwise_gaussian_kl_divergence(
        cp, cq, nr,
        mp == R_NilValue ? NULL : REAL(mp),
        mq == R_NilValue ? NULL : REAL(mq),
        &val);
    free(cp); free(cq);
    if (s_mq != R_NilValue) UNPROTECT(1);
    if (s_mp != R_NilValue) UNPROTECT(1);
    check_status(st);
    return Rf_ScalarReal(val);
}

SEXP r_gaussian_tse(SEXP s_cov, SEXP s_ns, SEXP s_seed) {
    size_t nr = 0, nc = 0;
    double *rm = r_mat_to_rm_f64(s_cov, &nr, &nc);
    double val = 0.0;
    nthwise_status_t st = nthwise_gaussian_tse_complexity(
        rm, nr, (size_t)Rf_asInteger(s_ns), (uint64_t)Rf_asInteger(s_seed), &val);
    free(rm);
    check_status(st);
    return Rf_ScalarReal(val);
}

SEXP r_gaussian_connected_info(SEXP s_cov, SEXP s_idxs, SEXP s_mo) {
    size_t nr = 0, nc = 0, ni = 0;
    double *rm = r_mat_to_rm_f64(s_cov, &nr, &nc);
    size_t *id = r_idx0(s_idxs, &ni);
    bool has_mo = (s_mo != R_NilValue);
    size_t d = (s_idxs == R_NilValue) ? nr : ni;
    size_t mo = has_mo ? (size_t)Rf_asInteger(s_mo) : d;
    size_t cap = mo > 0 ? mo - 1 : 0;
    double *buf = (double *)xmalloc(cap * sizeof(double));
    size_t out_len = 0;
    nthwise_status_t st = nthwise_gaussian_connected_information(rm, nr, id, ni, has_mo, mo, buf, &out_len);
    free(rm); free(id);
    if (st != NTHWISE_OK) { free(buf); check_status(st); }
    SEXP out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)out_len));
    if (out_len > 0) memcpy(REAL(out), buf, out_len * sizeof(double));
    free(buf);
    UNPROTECT(1);
    return out;
}

SEXP r_gaussian_ped(SEXP s_data, SEXP s_inp, SEXP s_cov) {
    size_t nv = 0, ns = 0, ni = 0, cr = 0, cc = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    double *cb = (s_cov == R_NilValue) ? NULL : r_mat_to_rm_f64(s_cov, &cr, &cc);
    size_t *inp = r_idx0(s_inp, &ni);
    nthwise_decomp_result_t *res = NULL;
    nthwise_status_t st = nthwise_gaussian_ped(db, nv, ns, inp, ni, cb, &res);
    free(db); free(cb); free(inp);
    check_status(st);
    return extract_decomp_and_free(res);
}

SEXP r_gaussian_pid(SEXP s_inp, SEXP s_tgt, SEXP s_data, SEXP s_cov, SEXP s_rf) {
    size_t ni = 0, nt = 0, nv = 0, ns = 0, cr = 0, cc = 0;
    size_t *inp = r_idx0(s_inp, &ni);
    size_t *tgt = r_idx0(s_tgt, &nt);
    double *db = (s_data == R_NilValue) ? NULL : r_mat_to_rm_f64(s_data, &nv, &ns);
    double *cb = (s_cov == R_NilValue) ? NULL : r_mat_to_rm_f64(s_cov, &cr, &cc);
    if (db == NULL) nv = cr;
    nthwise_decomp_result_t *res = NULL;
    nthwise_status_t st = nthwise_gaussian_pid(inp, ni, tgt, nt, db, nv, ns, cb, CHAR(STRING_ELT(s_rf, 0)), &res);
    free(inp); free(tgt); free(db); free(cb);
    check_status(st);
    return extract_decomp_and_free(res);
}

SEXP r_gaussian_phiid(SEXP s_inp, SEXP s_tgt, SEXP s_data, SEXP s_cov, SEXP s_rf) {
    size_t ni = 0, nt = 0, nv = 0, ns = 0, cr = 0, cc = 0;
    size_t *inp = r_idx0(s_inp, &ni);
    size_t *tgt = r_idx0(s_tgt, &nt);
    double *db = (s_data == R_NilValue) ? NULL : r_mat_to_rm_f64(s_data, &nv, &ns);
    double *cb = (s_cov == R_NilValue) ? NULL : r_mat_to_rm_f64(s_cov, &cr, &cc);
    if (db == NULL) nv = cr;
    nthwise_decomp_result_t *res = NULL;
    nthwise_status_t st = nthwise_gaussian_phiid(inp, ni, tgt, nt, db, nv, ns, cb, CHAR(STRING_ELT(s_rf, 0)), &res);
    free(inp); free(tgt); free(db); free(cb);
    check_status(st);
    return extract_decomp_and_free(res);
}

SEXP r_gaussian_gid(SEXP s_inp, SEXP s_data, SEXP s_cp, SEXP s_cq) {
    size_t ni = 0, nv = 0, ns = 0, r1 = 0, c1 = 0, r2 = 0, c2 = 0;
    size_t *inp = r_idx0(s_inp, &ni);
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    double *cp = r_mat_to_rm_f64(s_cp, &r1, &c1);
    double *cq = r_mat_to_rm_f64(s_cq, &r2, &c2);
    nthwise_decomp_result_t *res = NULL;
    nthwise_status_t st = nthwise_gaussian_gid(inp, ni, db, nv, ns, cp, cq, &res);
    free(inp); free(db); free(cp); free(cq);
    check_status(st);
    return extract_decomp_and_free(res);
}

SEXP r_gaussian_idep_pid(SEXP s_i0, SEXP s_i1, SEXP s_tgt, SEXP s_cov, SEXP s_data) {
    size_t n0 = 0, n1 = 0, nt = 0, nv = 0, ns = 0, cr = 0, cc = 0;
    size_t *i0 = r_idx0(s_i0, &n0);
    size_t *i1 = r_idx0(s_i1, &n1);
    size_t *tgt = r_idx0(s_tgt, &nt);
    double *db = (s_data == R_NilValue) ? NULL : r_mat_to_rm_f64(s_data, &nv, &ns);
    double *cb = (s_cov == R_NilValue) ? NULL : r_mat_to_rm_f64(s_cov, &cr, &cc);
    if (db == NULL) nv = cr;
    nthwise_idep_result_t res;
    nthwise_status_t st = nthwise_gaussian_idep_pid(i0, n0, i1, n1, tgt, nt, cb, db, nv, ns, &res);
    free(i0); free(i1); free(tgt); free(db); free(cb);
    check_status(st);
    return idep_to_r(res);
}

SEXP r_gaussian_irreducible_synergy(SEXP s_cov, SEXP s_inp) {
    size_t nr = 0, nc = 0, ni = 0;
    double *rm = r_mat_to_rm_f64(s_cov, &nr, &nc);
    size_t *inp = r_idx0(s_inp, &ni);
    bool flag = false;
    nthwise_status_t st = nthwise_gaussian_irreducible_synergy(rm, nr, inp, ni, &flag);
    free(rm); free(inp);
    check_status(st);
    return Rf_ScalarLogical(flag ? TRUE : FALSE);
}

SEXP r_gaussian_sa(SEXP s_cov, SEXP s_obj, SEXP s_sz, SEXP s_temp, SEXP s_cool, SEXP s_min_t, SEXP s_iters, SEXP s_win, SEXP s_thr, SEXP s_seed) {
    size_t nr = 0, nc = 0;
    double *rm = r_mat_to_rm_f64(s_cov, &nr, &nc);
    nthwise_sa_result_t *res = NULL;
    nthwise_status_t st = nthwise_gaussian_simulated_annealing(
        rm, nr, CHAR(STRING_ELT(s_obj, 0)), (size_t)Rf_asInteger(s_sz),
        Rf_asReal(s_temp), Rf_asReal(s_cool), Rf_asReal(s_min_t),
        (size_t)Rf_asInteger(s_iters), (size_t)Rf_asInteger(s_win),
        Rf_asReal(s_thr), (uint64_t)Rf_asInteger(s_seed), &res);
    free(rm);
    check_status(st);

    size_t slen = nthwise_sa_result_set_len(res);
    size_t tlen = nthwise_sa_result_trace_len(res);
    double bval = nthwise_sa_result_best_val(res);
    size_t *bset_c = (size_t *)xmalloc(slen * sizeof(size_t));
    SEXP s_trace = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)tlen));
    st = nthwise_sa_result_copy(res, bset_c, REAL(s_trace));
    nthwise_sa_result_free(res);
    if (st != NTHWISE_OK) { free(bset_c); UNPROTECT(1); check_status(st); }
    SEXP s_bset = PROTECT(Rf_allocVector(INTSXP, (R_xlen_t)slen));
    for (size_t i = 0; i < slen; ++i) INTEGER(s_bset)[i] = (int)bset_c[i] + 1;
    free(bset_c);
    SEXP s_bval = PROTECT(Rf_ScalarReal(bval));
    const char *names[3] = {"best_set", "best_val", "trace"};
    SEXP vals[3] = {s_bset, s_bval, s_trace};
    SEXP out = make_named_list(3, names, vals);
    UNPROTECT(3);
    return out;
}

/* =========================================================================
 * KNN
 * ========================================================================= */

SEXP r_knn_diff_ent(SEXP s_data, SEXP s_k, SEXP s_idxs, SEXP s_p, SEXP s_noise, SEXP s_seed) {
    size_t nv = 0, ns = 0, ni = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    size_t *id = r_idx0(s_idxs, &ni);
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns));
    nthwise_status_t st = nthwise_knn_differential_entropy(
        db, nv, ns, (size_t)Rf_asInteger(s_k), id, ni,
        Rf_asReal(s_p), Rf_asReal(s_noise), (uint64_t)Rf_asInteger(s_seed), &avg, REAL(loc));
    free(db); free(id);
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_knn_cond_ent(SEXP s_x, SEXP s_y, SEXP s_data, SEXP s_k, SEXP s_p) {
    size_t nv = 0, ns = 0, nx = 0, ny = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    size_t *ix = r_idx0(s_x, &nx);
    size_t *iy = r_idx0(s_y, &ny);
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns));
    nthwise_status_t st = nthwise_knn_conditional_entropy(
        ix, nx, iy, ny, (size_t)Rf_asInteger(s_k), db, nv, ns, Rf_asReal(s_p), &avg, REAL(loc));
    free(db); free(ix); free(iy);
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_knn_mi(SEXP s_x, SEXP s_y, SEXP s_data, SEXP s_k, SEXP s_alg, SEXP s_p) {
    size_t nv = 0, ns = 0, nx = 0, ny = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    size_t *ix = r_idx0(s_x, &nx);
    size_t *iy = r_idx0(s_y, &ny);
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns));
    nthwise_status_t st = nthwise_knn_mutual_information(
        ix, nx, iy, ny, (size_t)Rf_asInteger(s_k), db, nv, ns,
        (size_t)Rf_asInteger(s_alg), Rf_asReal(s_p), &avg, REAL(loc));
    free(db); free(ix); free(iy);
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_knn_cmi(SEXP s_x, SEXP s_y, SEXP s_z, SEXP s_data, SEXP s_k, SEXP s_p) {
    size_t nv = 0, ns = 0, nx = 0, ny = 0, nz = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    size_t *ix = r_idx0(s_x, &nx);
    size_t *iy = r_idx0(s_y, &ny);
    size_t *iz = r_idx0(s_z, &nz);
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns));
    nthwise_status_t st = nthwise_knn_conditional_mutual_information(
        ix, nx, iy, ny, iz, nz, (size_t)Rf_asInteger(s_k), db, nv, ns, Rf_asReal(s_p), &avg, REAL(loc));
    free(db); free(ix); free(iy); free(iz);
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_knn_kl(SEXP s_post, SEXP s_prior, SEXP s_k, SEXP s_p) {
    size_t nv = 0, npost = 0, nv2 = 0, nprior = 0;
    double *pb = r_mat_to_rm_f64(s_post, &nv, &npost);
    double *qb = r_mat_to_rm_f64(s_prior, &nv2, &nprior);
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)npost));
    nthwise_status_t st = nthwise_knn_kl_divergence(
        pb, nv, npost, qb, nprior, (size_t)Rf_asInteger(s_k), Rf_asReal(s_p), &avg, REAL(loc));
    free(pb); free(qb);
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_knn_tc(SEXP s_data, SEXP s_k, SEXP s_idxs, SEXP s_alg) {
    size_t nv = 0, ns = 0, ni = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    size_t *id = r_idx0(s_idxs, &ni);
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns));
    nthwise_status_t st = nthwise_knn_total_correlation(
        db, nv, ns, (size_t)Rf_asInteger(s_k), id, ni, (size_t)Rf_asInteger(s_alg), &avg, REAL(loc));
    free(db); free(id);
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

static SEXP knn_multi_common(
    SEXP s_data, SEXP s_k, SEXP s_idxs,
    nthwise_status_t (*fn)(const double *, size_t, size_t, size_t, const size_t *, size_t, double *, double *)
) {
    size_t nv = 0, ns = 0, ni = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    size_t *id = r_idx0(s_idxs, &ni);
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns));
    nthwise_status_t st = fn(db, nv, ns, (size_t)Rf_asInteger(s_k), id, ni, &avg, REAL(loc));
    free(db); free(id);
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_knn_dtc(SEXP d, SEXP k, SEXP i) { return knn_multi_common(d, k, i, nthwise_knn_dual_total_correlation); }
SEXP r_knn_sinfo(SEXP d, SEXP k, SEXP i) { return knn_multi_common(d, k, i, nthwise_knn_s_information); }
SEXP r_knn_oinfo(SEXP d, SEXP k, SEXP i) { return knn_multi_common(d, k, i, nthwise_knn_o_information); }
SEXP r_knn_desc(SEXP d, SEXP k, SEXP i) { return knn_multi_common(d, k, i, nthwise_knn_description_complexity); }

SEXP r_knn_coinfo(SEXP s_data, SEXP s_k, SEXP s_idxs, SEXP s_p) {
    size_t nv = 0, ns = 0, ni = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    size_t *id = r_idx0(s_idxs, &ni);
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns));
    nthwise_status_t st = nthwise_knn_co_information(
        db, nv, ns, (size_t)Rf_asInteger(s_k), id, ni, Rf_asReal(s_p), &avg, REAL(loc));
    free(db); free(id);
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_knn_ped(SEXP s_data, SEXP s_k, SEXP s_inp, SEXP s_p) {
    size_t nv = 0, ns = 0, ni = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    size_t *inp = r_idx0(s_inp, &ni);
    nthwise_decomp_result_t *res = NULL;
    nthwise_status_t st = nthwise_knn_ped(db, nv, ns, (size_t)Rf_asInteger(s_k), inp, ni, Rf_asReal(s_p), &res);
    free(db); free(inp);
    check_status(st);
    return extract_decomp_and_free(res);
}

SEXP r_knn_pid(SEXP s_inp, SEXP s_tgt, SEXP s_data, SEXP s_k, SEXP s_rf, SEXP s_alg, SEXP s_p) {
    size_t nv = 0, ns = 0, ni = 0, nt = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    size_t *inp = r_idx0(s_inp, &ni);
    size_t *tgt = r_idx0(s_tgt, &nt);
    nthwise_decomp_result_t *res = NULL;
    nthwise_status_t st = nthwise_knn_pid(
        inp, ni, tgt, nt, db, nv, ns, (size_t)Rf_asInteger(s_k),
        CHAR(STRING_ELT(s_rf, 0)), (size_t)Rf_asInteger(s_alg), Rf_asReal(s_p), &res);
    free(db); free(inp); free(tgt);
    check_status(st);
    return extract_decomp_and_free(res);
}

SEXP r_knn_phiid(SEXP s_inp, SEXP s_tgt, SEXP s_data, SEXP s_k, SEXP s_rf, SEXP s_alg, SEXP s_p) {
    size_t nv = 0, ns = 0, ni = 0, nt = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    size_t *inp = r_idx0(s_inp, &ni);
    size_t *tgt = r_idx0(s_tgt, &nt);
    nthwise_decomp_result_t *res = NULL;
    nthwise_status_t st = nthwise_knn_phiid(
        inp, ni, tgt, nt, db, nv, ns, (size_t)Rf_asInteger(s_k),
        CHAR(STRING_ELT(s_rf, 0)), (size_t)Rf_asInteger(s_alg), Rf_asReal(s_p), &res);
    free(db); free(inp); free(tgt);
    check_status(st);
    return extract_decomp_and_free(res);
}

SEXP r_knn_idep_pid(SEXP s_i0, SEXP s_i1, SEXP s_tgt, SEXP s_data, SEXP s_k, SEXP s_alg, SEXP s_p, SEXP s_bins, SEXP s_seed) {
    size_t nv = 0, ns = 0, n0 = 0, n1 = 0, nt = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    size_t *i0 = r_idx0(s_i0, &n0);
    size_t *i1 = r_idx0(s_i1, &n1);
    size_t *tgt = r_idx0(s_tgt, &nt);
    bool has_b = (s_bins != R_NilValue);
    size_t nb = has_b ? (size_t)Rf_asInteger(s_bins) : 0;
    nthwise_idep_result_t res;
    nthwise_status_t st = nthwise_knn_idep_pid(
        i0, n0, i1, n1, tgt, nt, db, nv, ns, (size_t)Rf_asInteger(s_k),
        (size_t)Rf_asInteger(s_alg), Rf_asReal(s_p), has_b, nb, (uint64_t)Rf_asInteger(s_seed), &res);
    free(db); free(i0); free(i1); free(tgt);
    check_status(st);
    return idep_to_r(res);
}

SEXP r_knn_sample_entropy(SEXP s_idx, SEXP s_data, SEXP s_m, SEXP s_r, SEXP s_norm_r, SEXP s_norm) {
    size_t nv = 0, ns = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    double val = 0.0;
    nthwise_status_t st = nthwise_knn_sample_entropy(
        (size_t)(Rf_asInteger(s_idx) - 1), db, nv, ns,
        (size_t)Rf_asInteger(s_m), Rf_asReal(s_r), Rf_asLogical(s_norm_r) != 0, Rf_asReal(s_norm), &val);
    free(db);
    check_status(st);
    return Rf_ScalarReal(val);
}

SEXP r_knn_cross_sample_entropy(SEXP s_ix, SEXP s_iy, SEXP s_data, SEXP s_m, SEXP s_r, SEXP s_norm) {
    size_t nv = 0, ns = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    double val = 0.0;
    nthwise_status_t st = nthwise_knn_cross_sample_entropy(
        (size_t)(Rf_asInteger(s_ix) - 1), (size_t)(Rf_asInteger(s_iy) - 1),
        db, nv, ns, (size_t)Rf_asInteger(s_m), Rf_asReal(s_r), Rf_asReal(s_norm), &val);
    free(db);
    check_status(st);
    return Rf_ScalarReal(val);
}

/* =========================================================================
 * Neural
 * ========================================================================= */

SEXP r_neural_flow_new(SEXP s_dim, SEXP s_ctx, SEXP s_layers, SEXP s_hidden, SEXP s_seed) {
    nthwise_flow_config_t cfg = parse_flow_cfg(s_layers, s_hidden, s_seed);
    nthwise_flow_t *flow = NULL;
    check_status(nthwise_flow_new((size_t)Rf_asInteger(s_dim), (size_t)Rf_asInteger(s_ctx), &cfg, &flow));
    SEXP ptr = PROTECT(R_MakeExternalPtr(flow, R_NilValue, R_NilValue));
    R_RegisterCFinalizerEx(ptr, flow_finalizer, TRUE);
    UNPROTECT(1);
    return ptr;
}

SEXP r_neural_flow_fit(SEXP s_flow, SEXP s_data, SEXP s_ctx, SEXP s_bs, SEXP s_lr, SEXP s_ep, SEXP s_seed) {
    nthwise_flow_t *f = get_flow_ptr(s_flow);
    size_t ns = 0, nv = 0, cr = 0, cc = 0;
    double *db = r_mat_to_rm_f64(s_data, &ns, &nv);
    double *cb = (s_ctx == R_NilValue) ? NULL : r_mat_to_rm_f64(s_ctx, &cr, &cc);
    nthwise_train_config_t tc = parse_train_cfg(s_bs, s_lr, s_ep, s_seed);
    nthwise_status_t st = nthwise_flow_fit(f, db, ns, cb, &tc);
    free(db); free(cb);
    check_status(st);
    return R_NilValue;
}

SEXP r_neural_flow_log_prob(SEXP s_flow, SEXP s_data, SEXP s_ctx) {
    nthwise_flow_t *f = get_flow_ptr(s_flow);
    size_t ns = 0, nv = 0, cr = 0, cc = 0;
    double *db = r_mat_to_rm_f64(s_data, &ns, &nv);
    double *cb = (s_ctx == R_NilValue) ? NULL : r_mat_to_rm_f64(s_ctx, &cr, &cc);
    SEXP out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns));
    nthwise_status_t st = nthwise_flow_log_prob(f, db, ns, cb, REAL(out));
    free(db); free(cb);
    UNPROTECT(1);
    check_status(st);
    return out;
}

SEXP r_neural_flow_evaluate(SEXP s_flow, SEXP s_data, SEXP s_ctx) {
    nthwise_flow_t *f = get_flow_ptr(s_flow);
    size_t ns = 0, nv = 0, cr = 0, cc = 0;
    double *db = r_mat_to_rm_f64(s_data, &ns, &nv);
    double *cb = (s_ctx == R_NilValue) ? NULL : r_mat_to_rm_f64(s_ctx, &cr, &cc);
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns));
    nthwise_status_t st = nthwise_flow_evaluate(f, db, ns, cb, &avg, REAL(loc));
    free(db); free(cb);
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_neural_flow_sample(SEXP s_flow, SEXP s_ns, SEXP s_ctx, SEXP s_seed) {
    nthwise_flow_t *f = get_flow_ptr(s_flow);
    size_t ns = (size_t)Rf_asInteger(s_ns);
    size_t d = nthwise_flow_dim(f);
    size_t cr = 0, cc = 0;
    double *cb = (s_ctx == R_NilValue) ? NULL : r_mat_to_rm_f64(s_ctx, &cr, &cc);
    double *buf = (double *)xmalloc(ns * d * sizeof(double));
    nthwise_status_t st = nthwise_flow_sample(f, ns, cb, (uint64_t)Rf_asInteger(s_seed), buf);
    free(cb);
    if (st != NTHWISE_OK) { free(buf); check_status(st); }
    SEXP out = rm_to_r_mat_f64(buf, ns, d);
    free(buf);
    return out;
}

SEXP r_neural_diff_ent(SEXP s_idxs, SEXP s_data, SEXP s_layers, SEXP s_hidden, SEXP s_bs, SEXP s_lr, SEXP s_ep, SEXP s_seed) {
    size_t ns = 0, nv = 0, ni = 0;
    double *db = r_mat_to_rm_f64(s_data, &ns, &nv);
    size_t *id = r_idx0(s_idxs, &ni);
    nthwise_flow_config_t fc = parse_flow_cfg(s_layers, s_hidden, s_seed);
    nthwise_train_config_t tc = parse_train_cfg(s_bs, s_lr, s_ep, s_seed);
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns));
    nthwise_status_t st = nthwise_neural_differential_entropy(id, ni, db, ns, nv, NULL, 0, &fc, &tc, &avg, REAL(loc), NULL);
    free(db); free(id);
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_neural_mi(SEXP s_x, SEXP s_y, SEXP s_data, SEXP s_layers, SEXP s_hidden, SEXP s_bs, SEXP s_lr, SEXP s_ep, SEXP s_seed) {
    size_t ns = 0, nv = 0, nx = 0, ny = 0;
    double *db = r_mat_to_rm_f64(s_data, &ns, &nv);
    size_t *ix = r_idx0(s_x, &nx);
    size_t *iy = r_idx0(s_y, &ny);
    nthwise_flow_config_t fc = parse_flow_cfg(s_layers, s_hidden, s_seed);
    nthwise_train_config_t tc = parse_train_cfg(s_bs, s_lr, s_ep, s_seed);
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns));
    nthwise_status_t st = nthwise_neural_mutual_information(ix, nx, iy, ny, db, ns, nv, NULL, 0, &fc, &tc, &avg, REAL(loc));
    free(db); free(ix); free(iy);
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_neural_tc(SEXP s_idxs, SEXP s_data, SEXP s_layers, SEXP s_hidden, SEXP s_bs, SEXP s_lr, SEXP s_ep, SEXP s_seed) {
    size_t ns = 0, nv = 0, ni = 0;
    double *db = r_mat_to_rm_f64(s_data, &ns, &nv);
    size_t *id = r_idx0(s_idxs, &ni);
    nthwise_flow_config_t fc = parse_flow_cfg(s_layers, s_hidden, s_seed);
    nthwise_train_config_t tc = parse_train_cfg(s_bs, s_lr, s_ep, s_seed);
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns));
    nthwise_status_t st = nthwise_neural_total_correlation(id, ni, db, ns, nv, NULL, 0, &fc, &tc, &avg, REAL(loc));
    free(db); free(id);
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_neural_oinfo(SEXP s_idxs, SEXP s_data, SEXP s_layers, SEXP s_hidden, SEXP s_bs, SEXP s_lr, SEXP s_ep, SEXP s_seed) {
    size_t ns = 0, nv = 0, ni = 0;
    double *db = r_mat_to_rm_f64(s_data, &ns, &nv);
    size_t *id = r_idx0(s_idxs, &ni);
    nthwise_flow_config_t fc = parse_flow_cfg(s_layers, s_hidden, s_seed);
    nthwise_train_config_t tc = parse_train_cfg(s_bs, s_lr, s_ep, s_seed);
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns));
    nthwise_status_t st = nthwise_neural_o_information(id, ni, db, ns, nv, NULL, 0, &fc, &tc, &avg, REAL(loc));
    free(db); free(id);
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_neural_pid(SEXP s_inp, SEXP s_tgt, SEXP s_data, SEXP s_rf, SEXP s_layers, SEXP s_hidden, SEXP s_bs, SEXP s_lr, SEXP s_ep, SEXP s_seed) {
    size_t ns = 0, nv = 0, ni = 0, nt = 0;
    double *db = r_mat_to_rm_f64(s_data, &ns, &nv);
    size_t *inp = r_idx0(s_inp, &ni);
    size_t *tgt = r_idx0(s_tgt, &nt);
    nthwise_flow_config_t fc = parse_flow_cfg(s_layers, s_hidden, s_seed);
    nthwise_train_config_t tc = parse_train_cfg(s_bs, s_lr, s_ep, s_seed);
    nthwise_decomp_result_t *res = NULL;
    nthwise_status_t st = nthwise_neural_pid(inp, ni, tgt, nt, db, ns, nv, NULL, 0, CHAR(STRING_ELT(s_rf, 0)), &fc, &tc, &res);
    free(db); free(inp); free(tgt);
    check_status(st);
    return extract_decomp_and_free(res);
}

/* =========================================================================
 * Mixed
 * ========================================================================= */

static SEXP mixed_pair_fn(
    SEXP s_d, SEXP s_c, SEXP s_est, SEXP s_k,
    nthwise_status_t (*fn)(const int64_t *, size_t, const double *, size_t, size_t, const char *, size_t, double *, double *)
) {
    size_t nd = 0, ns1 = 0, nc = 0, ns2 = 0;
    int64_t *dv = r_mat_to_rm_i64(s_d, &nd, &ns1);
    double *cv = r_mat_to_rm_f64(s_c, &nc, &ns2);
    if (ns1 != ns2) { free(dv); free(cv); Rf_error("discrete and continuous must have equal ncol"); }
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns1));
    nthwise_status_t st = fn(dv, nd, cv, nc, ns1, CHAR(STRING_ELT(s_est, 0)), (size_t)Rf_asInteger(s_k), &avg, REAL(loc));
    free(dv); free(cv);
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_mixed_shannon_entropy(SEXP d, SEXP c, SEXP e, SEXP k) { return mixed_pair_fn(d, c, e, k, nthwise_mixed_shannon_entropy); }
SEXP r_mixed_mi(SEXP d, SEXP c, SEXP e, SEXP k) { return mixed_pair_fn(d, c, e, k, nthwise_mixed_mutual_information); }

SEXP r_mixed_cond_ent(SEXP s_d, SEXP s_c, SEXP s_cond, SEXP s_est, SEXP s_k) {
    size_t nd = 0, ns1 = 0, nc = 0, ns2 = 0;
    int64_t *dv = r_mat_to_rm_i64(s_d, &nd, &ns1);
    double *cv = r_mat_to_rm_f64(s_c, &nc, &ns2);
    if (ns1 != ns2) { free(dv); free(cv); Rf_error("discrete and continuous must have equal ncol"); }
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns1));
    nthwise_status_t st = nthwise_mixed_conditional_entropy(
        dv, nd, cv, nc, ns1, CHAR(STRING_ELT(s_cond, 0)), CHAR(STRING_ELT(s_est, 0)),
        (size_t)Rf_asInteger(s_k), &avg, REAL(loc));
    free(dv); free(cv);
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_mixed_cmi(SEXP s_x, SEXP s_y, SEXP s_z, SEXP s_d, SEXP s_c, SEXP s_est, SEXP s_k) {
    size_t nd = 0, ns1 = 0, nc = 0, ns2 = 0, nx = 0, ny = 0, nz = 0;
    int64_t *dv = r_mat_to_rm_i64(s_d, &nd, &ns1);
    double *cv = r_mat_to_rm_f64(s_c, &nc, &ns2);
    size_t *ix = r_idx0(s_x, &nx);
    size_t *iy = r_idx0(s_y, &ny);
    size_t *iz = r_idx0(s_z, &nz);
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns1));
    nthwise_status_t st = nthwise_mixed_conditional_mutual_information(
        ix, nx, iy, ny, iz, nz, dv, nd, cv, nc, ns1,
        CHAR(STRING_ELT(s_est, 0)), (size_t)Rf_asInteger(s_k), &avg, REAL(loc));
    free(dv); free(cv); free(ix); free(iy); free(iz);
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

static SEXP mixed_multi_fn(
    SEXP s_d, SEXP s_c, SEXP s_idxs, SEXP s_est, SEXP s_k,
    nthwise_status_t (*fn)(const int64_t *, size_t, const double *, size_t, size_t, const size_t *, size_t, const char *, size_t, double *, double *)
) {
    size_t nd = 0, ns1 = 0, nc = 0, ns2 = 0, ni = 0;
    int64_t *dv = r_mat_to_rm_i64(s_d, &nd, &ns1);
    double *cv = r_mat_to_rm_f64(s_c, &nc, &ns2);
    size_t *id = r_idx0(s_idxs, &ni);
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns1));
    nthwise_status_t st = fn(dv, nd, cv, nc, ns1, id, ni, CHAR(STRING_ELT(s_est, 0)), (size_t)Rf_asInteger(s_k), &avg, REAL(loc));
    free(dv); free(cv); free(id);
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_mixed_tc(SEXP d, SEXP c, SEXP i, SEXP e, SEXP k) { return mixed_multi_fn(d, c, i, e, k, nthwise_mixed_total_correlation); }
SEXP r_mixed_dtc(SEXP d, SEXP c, SEXP i, SEXP e, SEXP k) { return mixed_multi_fn(d, c, i, e, k, nthwise_mixed_dual_total_correlation); }
SEXP r_mixed_sinfo(SEXP d, SEXP c, SEXP i, SEXP e, SEXP k) { return mixed_multi_fn(d, c, i, e, k, nthwise_mixed_s_information); }
SEXP r_mixed_oinfo(SEXP d, SEXP c, SEXP i, SEXP e, SEXP k) { return mixed_multi_fn(d, c, i, e, k, nthwise_mixed_o_information); }

SEXP r_mixed_pid(SEXP s_inp, SEXP s_tgt, SEXP s_d, SEXP s_c, SEXP s_rf, SEXP s_est, SEXP s_k) {
    size_t nd = 0, ns1 = 0, nc = 0, ns2 = 0, ni = 0, nt = 0;
    int64_t *dv = r_mat_to_rm_i64(s_d, &nd, &ns1);
    double *cv = r_mat_to_rm_f64(s_c, &nc, &ns2);
    size_t *inp = r_idx0(s_inp, &ni);
    size_t *tgt = r_idx0(s_tgt, &nt);
    nthwise_decomp_result_t *res = NULL;
    nthwise_status_t st = nthwise_mixed_pid(
        inp, ni, tgt, nt, dv, nd, cv, nc, ns1,
        CHAR(STRING_ELT(s_rf, 0)), CHAR(STRING_ELT(s_est, 0)), (size_t)Rf_asInteger(s_k), &res);
    free(dv); free(cv); free(inp); free(tgt);
    check_status(st);
    return extract_decomp_and_free(res);
}

SEXP r_mixed_idep_pid(SEXP s_i0, SEXP s_i1, SEXP s_tgt, SEXP s_d, SEXP s_c, SEXP s_est, SEXP s_k, SEXP s_bins, SEXP s_seed) {
    size_t nd = 0, ns1 = 0, nc = 0, ns2 = 0, n0 = 0, n1 = 0, nt = 0;
    int64_t *dv = r_mat_to_rm_i64(s_d, &nd, &ns1);
    double *cv = r_mat_to_rm_f64(s_c, &nc, &ns2);
    size_t *i0 = r_idx0(s_i0, &n0);
    size_t *i1 = r_idx0(s_i1, &n1);
    size_t *tgt = r_idx0(s_tgt, &nt);
    bool has_b = (s_bins != R_NilValue);
    size_t nb = has_b ? (size_t)Rf_asInteger(s_bins) : 0;
    nthwise_idep_result_t res;
    nthwise_status_t st = nthwise_mixed_idep_pid(
        i0, n0, i1, n1, tgt, nt, dv, nd, cv, nc, ns1,
        CHAR(STRING_ELT(s_est, 0)), (size_t)Rf_asInteger(s_k), has_b, nb, (uint64_t)Rf_asInteger(s_seed), &res);
    free(dv); free(cv); free(i0); free(i1); free(tgt);
    check_status(st);
    return idep_to_r(res);
}

/* =========================================================================
 * Impact
 * ========================================================================= */

SEXP r_impact_fit_decay_curve(SEXP s_lags, SEXP s_vals, SEXP s_model, SEXP s_horizon) {
    SEXP lv = PROTECT(Rf_coerceVector(s_lags, REALSXP));
    SEXP vv = PROTECT(Rf_coerceVector(s_vals, REALSXP));
    size_t n = (size_t)Rf_xlength(lv);
    nthwise_decay_fit_t *fit = NULL;
    nthwise_status_t st = nthwise_impact_fit_decay_curve(
        REAL(lv), REAL(vv), n, CHAR(STRING_ELT(s_model, 0)), CHAR(STRING_ELT(s_horizon, 0)), &fit);
    UNPROTECT(2);
    check_status(st);

    size_t np = nthwise_decay_fit_n_params(fit);
    size_t nl = nthwise_decay_fit_n_lags(fit);
    SEXP s_imp = PROTECT(Rf_ScalarReal(nthwise_decay_fit_impact(fit)));
    SEXP s_asym = PROTECT(Rf_ScalarReal(nthwise_decay_fit_asymptotic(fit)));
    SEXP s_mse = PROTECT(Rf_ScalarReal(nthwise_decay_fit_mse(fit)));
    SEXP s_params = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)np));
    SEXP s_fitted = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)nl));
    st = nthwise_decay_fit_copy(fit, REAL(s_params), REAL(s_fitted));
    nthwise_decay_fit_free(fit);
    if (st != NTHWISE_OK) { UNPROTECT(5); check_status(st); }
    const char *names[5] = {"impact", "asymptotic", "params", "fitted", "mse"};
    SEXP vals[5] = {s_imp, s_asym, s_params, s_fitted, s_mse};
    SEXP out = make_named_list(5, names, vals);
    UNPROTECT(5);
    return out;
}

SEXP r_impact_fit_decay_matrix(SEXP s_mi, SEXP s_lags, SEXP s_model, SEXP s_horizon) {
    size_t nn = 0, nl = 0;
    double *mi = r_mat_to_rm_f64(s_mi, &nn, &nl);
    SEXP lv = PROTECT(Rf_coerceVector(s_lags, REALSXP));
    nthwise_impact_result_t *res = NULL;
    nthwise_status_t st = nthwise_impact_fit_decay_matrix(
        mi, nn, nl, REAL(lv), CHAR(STRING_ELT(s_model, 0)), CHAR(STRING_ELT(s_horizon, 0)), &res);
    free(mi);
    UNPROTECT(1);
    check_status(st);
    return extract_impact_and_free(res);
}

SEXP r_impact_node_roles(SEXP s_imp, SEXP s_asym) {
    SEXP iv = PROTECT(Rf_coerceVector(s_imp, REALSXP));
    SEXP av = PROTECT(Rf_coerceVector(s_asym, REALSXP));
    size_t n = (size_t)Rf_xlength(iv);
    SEXP out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)n));
    nthwise_status_t st = nthwise_impact_node_roles(REAL(iv), REAL(av), n, REAL(out));
    UNPROTECT(3);
    check_status(st);
    return out;
}

SEXP r_impact_exact_markov_decay(SEXP s_tm, SEXP s_st, SEXP s_init, SEXP s_lags, SEXP s_mode) {
    size_t ns = 0, ns2 = 0, sr = 0, nn = 0, nl = 0;
    double *tm = r_mat_to_rm_f64(s_tm, &ns, &ns2);
    int64_t *st_tbl = r_mat_to_rm_i64(s_st, &sr, &nn);
    SEXP init = (s_init == R_NilValue) ? R_NilValue : PROTECT(Rf_coerceVector(s_init, REALSXP));
    size_t *lg = r_usize_vec(s_lags, &nl);
    double *out_rm = (double *)xmalloc(nn * nl * sizeof(double));
    nthwise_status_t st = nthwise_impact_exact_markov_decay(
        tm, ns, st_tbl, nn, init == R_NilValue ? NULL : REAL(init), lg, nl, CHAR(STRING_ELT(s_mode, 0)), out_rm);
    free(tm); free(st_tbl); free(lg);
    if (s_init != R_NilValue) UNPROTECT(1);
    if (st != NTHWISE_OK) { free(out_rm); check_status(st); }
    SEXP out = rm_to_r_mat_f64(out_rm, nn, nl);
    free(out_rm);
    return out;
}

SEXP r_impact_exact_markov(SEXP s_tm, SEXP s_st, SEXP s_init, SEXP s_lags, SEXP s_mode, SEXP s_model, SEXP s_horizon) {
    size_t ns = 0, ns2 = 0, sr = 0, nn = 0, nl = 0;
    double *tm = r_mat_to_rm_f64(s_tm, &ns, &ns2);
    int64_t *st_tbl = r_mat_to_rm_i64(s_st, &sr, &nn);
    SEXP init = (s_init == R_NilValue) ? R_NilValue : PROTECT(Rf_coerceVector(s_init, REALSXP));
    size_t *lg = r_usize_vec(s_lags, &nl);
    nthwise_impact_result_t *res = NULL;
    nthwise_status_t st = nthwise_impact_exact_markov(
        tm, ns, st_tbl, nn, init == R_NilValue ? NULL : REAL(init), lg, nl,
        CHAR(STRING_ELT(s_mode, 0)), CHAR(STRING_ELT(s_model, 0)), CHAR(STRING_ELT(s_horizon, 0)), &res);
    free(tm); free(st_tbl); free(lg);
    if (s_init != R_NilValue) UNPROTECT(1);
    check_status(st);
    return extract_impact_and_free(res);
}

SEXP r_impact_discrete_decay(SEXP s_data, SEXP s_lags, SEXP s_tgts, SEXP s_srcs, SEXP s_mode, SEXP s_bias) {
    size_t nv = 0, ns = 0, nl = 0, nt = 0, nsrc = 0;
    int64_t *db = r_mat_to_rm_i64(s_data, &nv, &ns);
    size_t *lg = r_usize_vec(s_lags, &nl);
    size_t *tgts = r_idx0(s_tgts, &nt);
    size_t *srcs = r_idx0(s_srcs, &nsrc);
    size_t n_out = (s_tgts == R_NilValue) ? nv : nt;
    double *out_rm = (double *)xmalloc(n_out * nl * sizeof(double));
    nthwise_status_t st = nthwise_impact_discrete_decay(
        db, nv, ns, lg, nl, tgts, nt, srcs, nsrc,
        CHAR(STRING_ELT(s_mode, 0)), Rf_asLogical(s_bias) != 0, out_rm);
    free(db); free(lg); free(tgts); free(srcs);
    if (st != NTHWISE_OK) { free(out_rm); check_status(st); }
    SEXP out = rm_to_r_mat_f64(out_rm, n_out, nl);
    free(out_rm);
    return out;
}

SEXP r_impact_discrete(SEXP s_data, SEXP s_lags, SEXP s_tgts, SEXP s_srcs, SEXP s_mode, SEXP s_model, SEXP s_horizon, SEXP s_bias) {
    size_t nv = 0, ns = 0, nl = 0, nt = 0, nsrc = 0;
    int64_t *db = r_mat_to_rm_i64(s_data, &nv, &ns);
    size_t *lg = r_usize_vec(s_lags, &nl);
    size_t *tgts = r_idx0(s_tgts, &nt);
    size_t *srcs = r_idx0(s_srcs, &nsrc);
    nthwise_impact_result_t *res = NULL;
    nthwise_status_t st = nthwise_impact_discrete(
        db, nv, ns, lg, nl, tgts, nt, srcs, nsrc,
        CHAR(STRING_ELT(s_mode, 0)), CHAR(STRING_ELT(s_model, 0)),
        CHAR(STRING_ELT(s_horizon, 0)), Rf_asLogical(s_bias) != 0, &res);
    free(db); free(lg); free(tgts); free(srcs);
    check_status(st);
    return extract_impact_and_free(res);
}

SEXP r_impact_gaussian_decay(SEXP s_data, SEXP s_lags, SEXP s_tgts, SEXP s_srcs, SEXP s_mode) {
    size_t nv = 0, ns = 0, nl = 0, nt = 0, nsrc = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    size_t *lg = r_usize_vec(s_lags, &nl);
    size_t *tgts = r_idx0(s_tgts, &nt);
    size_t *srcs = r_idx0(s_srcs, &nsrc);
    size_t n_out = (s_tgts == R_NilValue) ? nv : nt;
    double *out_rm = (double *)xmalloc(n_out * nl * sizeof(double));
    nthwise_status_t st = nthwise_impact_gaussian_decay(
        db, nv, ns, lg, nl, tgts, nt, srcs, nsrc, CHAR(STRING_ELT(s_mode, 0)), out_rm);
    free(db); free(lg); free(tgts); free(srcs);
    if (st != NTHWISE_OK) { free(out_rm); check_status(st); }
    SEXP out = rm_to_r_mat_f64(out_rm, n_out, nl);
    free(out_rm);
    return out;
}

SEXP r_impact_gaussian(SEXP s_data, SEXP s_lags, SEXP s_tgts, SEXP s_srcs, SEXP s_mode, SEXP s_model, SEXP s_horizon) {
    size_t nv = 0, ns = 0, nl = 0, nt = 0, nsrc = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    size_t *lg = r_usize_vec(s_lags, &nl);
    size_t *tgts = r_idx0(s_tgts, &nt);
    size_t *srcs = r_idx0(s_srcs, &nsrc);
    nthwise_impact_result_t *res = NULL;
    nthwise_status_t st = nthwise_impact_gaussian(
        db, nv, ns, lg, nl, tgts, nt, srcs, nsrc,
        CHAR(STRING_ELT(s_mode, 0)), CHAR(STRING_ELT(s_model, 0)),
        CHAR(STRING_ELT(s_horizon, 0)), &res);
    free(db); free(lg); free(tgts); free(srcs);
    check_status(st);
    return extract_impact_and_free(res);
}

/* =========================================================================
 * ePID
 * ========================================================================= */

SEXP r_epid_acib(SEXP s_src, SEXP s_tgt, SEXP s_rem, SEXP s_kmax, SEXP s_kmin, SEXP s_alpha, SEXP s_tol, SEXP s_iter) {
    SEXP si = PROTECT(Rf_coerceVector(s_src, INTSXP));
    SEXP ti = PROTECT(Rf_coerceVector(s_tgt, INTSXP));
    size_t nrem = 0, ns = 0;
    int64_t *rem = r_mat_to_rm_i64(s_rem, &nrem, &ns);
    int64_t *sb = (int64_t *)xmalloc(ns * sizeof(int64_t));
    int64_t *tb = (int64_t *)xmalloc(ns * sizeof(int64_t));
    for (size_t i = 0; i < ns; ++i) {
        sb[i] = (int64_t)INTEGER(si)[i];
        tb[i] = (int64_t)INTEGER(ti)[i];
    }
    nthwise_acib_result_t *res = NULL;
    nthwise_status_t st = nthwise_epid_acib_embedding(
        sb, tb, rem, nrem, ns, (size_t)Rf_asInteger(s_kmax), (size_t)Rf_asInteger(s_kmin),
        Rf_asReal(s_alpha), Rf_asReal(s_tol), (size_t)Rf_asInteger(s_iter), &res);
    free(sb); free(tb); free(rem);
    UNPROTECT(2);
    check_status(st);

    nthwise_acib_summary_t sm;
    check_status(nthwise_acib_result_summary(res, &sm));
    int64_t *emb = (int64_t *)xmalloc(sm.n_samples * sizeof(int64_t));
    st = nthwise_acib_result_copy_embedding(res, emb);
    nthwise_acib_result_free(res);
    if (st != NTHWISE_OK) { free(emb); check_status(st); }
    SEXP s_emb = PROTECT(Rf_allocVector(INTSXP, (R_xlen_t)sm.n_samples));
    for (size_t i = 0; i < sm.n_samples; ++i) INTEGER(s_emb)[i] = (int)emb[i];
    free(emb);

    const char *names[8] = {
        "embedding", "k_realized", "n_unique_remainder", "cmi_full",
        "cmi_embedded", "relative_cmi_loss", "mi_rem_full", "mi_rem_embedded"
    };
    SEXP vals[8];
    vals[0] = s_emb;
    vals[1] = PROTECT(Rf_ScalarInteger((int)sm.k_realized));
    vals[2] = PROTECT(Rf_ScalarInteger((int)sm.n_unique_remainder));
    vals[3] = PROTECT(Rf_ScalarReal(sm.cmi_full));
    vals[4] = PROTECT(Rf_ScalarReal(sm.cmi_embedded));
    vals[5] = PROTECT(Rf_ScalarReal(sm.relative_cmi_loss));
    vals[6] = PROTECT(Rf_ScalarReal(sm.mi_rem_full));
    vals[7] = PROTECT(Rf_ScalarReal(sm.mi_rem_embedded));
    SEXP out = make_named_list(8, names, vals);
    UNPROTECT(8);
    return out;
}

SEXP r_epid_cap_cardinality(SEXP s_vals, SEXP s_max_card) {
    SEXP vi = PROTECT(Rf_coerceVector(s_vals, INTSXP));
    size_t n = (size_t)Rf_xlength(vi);
    int64_t *in_b = (int64_t *)xmalloc(n * sizeof(int64_t));
    int64_t *out_b = (int64_t *)xmalloc(n * sizeof(int64_t));
    for (size_t i = 0; i < n; ++i) in_b[i] = (int64_t)INTEGER(vi)[i];
    nthwise_status_t st = nthwise_epid_cap_cardinality(in_b, n, (size_t)Rf_asInteger(s_max_card), out_b);
    free(in_b);
    UNPROTECT(1);
    if (st != NTHWISE_OK) { free(out_b); check_status(st); }
    SEXP out = PROTECT(Rf_allocVector(INTSXP, (R_xlen_t)n));
    for (size_t i = 0; i < n; ++i) INTEGER(out)[i] = (int)out_b[i];
    free(out_b);
    UNPROTECT(1);
    return out;
}

SEXP r_epid_pair(SEXP s_data, SEXP s_src, SEXP s_tgt, SEXP s_rem, SEXP s_max_rem, SEXP s_red, SEXP s_kmax, SEXP s_kmin, SEXP s_alpha, SEXP s_tol, SEXP s_iter, SEXP s_max_card) {
    size_t nv = 0, ns = 0, nrem = 0;
    int64_t *db = r_mat_to_rm_i64(s_data, &nv, &ns);
    size_t *rem = r_idx0(s_rem, &nrem);
    bool has_mr = (s_max_rem != R_NilValue);
    size_t mr = has_mr ? (size_t)Rf_asInteger(s_max_rem) : 0;
    bool has_mc = (s_max_card != R_NilValue);
    size_t mc = has_mc ? (size_t)Rf_asInteger(s_max_card) : 0;
    nthwise_epid_pair_result_t *res = NULL;
    nthwise_status_t st = nthwise_epid_pair(
        db, nv, ns, (size_t)(Rf_asInteger(s_src) - 1), (size_t)(Rf_asInteger(s_tgt) - 1),
        rem, nrem, has_mr, mr, CHAR(STRING_ELT(s_red, 0)),
        (size_t)Rf_asInteger(s_kmax), (size_t)Rf_asInteger(s_kmin),
        Rf_asReal(s_alpha), Rf_asReal(s_tol), (size_t)Rf_asInteger(s_iter),
        has_mc, mc, &res);
    free(db); free(rem);
    check_status(st);

    nthwise_epid_pair_summary_t sm;
    check_status(nthwise_epid_pair_result_summary(res, &sm));
    int64_t *emb = (int64_t *)xmalloc(sm.n_samples * sizeof(int64_t));
    st = nthwise_epid_pair_result_copy_embedding(res, emb);
    nthwise_epid_pair_result_free(res);
    if (st != NTHWISE_OK) { free(emb); check_status(st); }
    SEXP s_emb = PROTECT(Rf_allocVector(INTSXP, (R_xlen_t)sm.n_samples));
    for (size_t i = 0; i < sm.n_samples; ++i) INTEGER(s_emb)[i] = (int)emb[i];
    free(emb);

    const char *names[14] = {
        "source_idx", "target_idx", "redundant", "unique_source", "unique_remainder",
        "synergistic", "total_mi", "target_entropy", "cmi", "ncmi",
        "cmi_embedded", "relative_cmi_loss", "k_realized", "embedding"
    };
    SEXP vals[14];
    vals[0] = PROTECT(Rf_ScalarInteger((int)sm.source_idx + 1));
    vals[1] = PROTECT(Rf_ScalarInteger((int)sm.target_idx + 1));
    vals[2] = PROTECT(Rf_ScalarReal(sm.redundant));
    vals[3] = PROTECT(Rf_ScalarReal(sm.unique_source));
    vals[4] = PROTECT(Rf_ScalarReal(sm.unique_remainder));
    vals[5] = PROTECT(Rf_ScalarReal(sm.synergistic));
    vals[6] = PROTECT(Rf_ScalarReal(sm.total_mi));
    vals[7] = PROTECT(Rf_ScalarReal(sm.target_entropy));
    vals[8] = PROTECT(Rf_ScalarReal(sm.cmi));
    vals[9] = PROTECT(Rf_ScalarReal(sm.ncmi));
    vals[10] = PROTECT(Rf_ScalarReal(sm.cmi_embedded));
    vals[11] = PROTECT(Rf_ScalarReal(sm.relative_cmi_loss));
    vals[12] = PROTECT(Rf_ScalarInteger((int)sm.k_realized));
    vals[13] = s_emb;
    SEXP out = make_named_list(14, names, vals);
    UNPROTECT(14);
    return out;
}

SEXP r_epid_network(SEXP s_data, SEXP s_max_rem, SEXP s_red, SEXP s_kmax, SEXP s_kmin, SEXP s_alpha, SEXP s_tol, SEXP s_iter, SEXP s_max_card) {
    size_t nv = 0, ns = 0;
    int64_t *db = r_mat_to_rm_i64(s_data, &nv, &ns);
    bool has_mr = (s_max_rem != R_NilValue);
    size_t mr = has_mr ? (size_t)Rf_asInteger(s_max_rem) : 0;
    bool has_mc = (s_max_card != R_NilValue);
    size_t mc = has_mc ? (size_t)Rf_asInteger(s_max_card) : 0;
    nthwise_epid_network_result_t *res = NULL;
    nthwise_status_t st = nthwise_epid_network(
        db, nv, ns, has_mr, mr, CHAR(STRING_ELT(s_red, 0)),
        (size_t)Rf_asInteger(s_kmax), (size_t)Rf_asInteger(s_kmin),
        Rf_asReal(s_alpha), Rf_asReal(s_tol), (size_t)Rf_asInteger(s_iter),
        has_mc, mc, &res);
    free(db);
    check_status(st);

    size_t p = nthwise_epid_network_result_n_vars(res);
    size_t n2 = p * p;
    double *red = (double *)xmalloc(n2 * sizeof(double));
    double *us = (double *)xmalloc(n2 * sizeof(double));
    double *ur = (double *)xmalloc(n2 * sizeof(double));
    double *syn = (double *)xmalloc(n2 * sizeof(double));
    double *tmi = (double *)xmalloc(n2 * sizeof(double));
    double *cmi = (double *)xmalloc(n2 * sizeof(double));
    double *ncmi = (double *)xmalloc(n2 * sizeof(double));
    int64_t *krel = (int64_t *)xmalloc(n2 * sizeof(int64_t));
    st = nthwise_epid_network_result_copy(res, red, us, ur, syn, tmi, NULL, NULL, NULL, NULL, cmi, ncmi, krel);
    nthwise_epid_network_result_free(res);
    if (st != NTHWISE_OK) {
        free(red); free(us); free(ur); free(syn); free(tmi); free(cmi); free(ncmi); free(krel);
        check_status(st);
    }
    SEXP vals[8];
    vals[0] = PROTECT(rm_to_r_mat_f64(red, p, p));
    vals[1] = PROTECT(rm_to_r_mat_f64(us, p, p));
    vals[2] = PROTECT(rm_to_r_mat_f64(ur, p, p));
    vals[3] = PROTECT(rm_to_r_mat_f64(syn, p, p));
    vals[4] = PROTECT(rm_to_r_mat_f64(tmi, p, p));
    vals[5] = PROTECT(rm_to_r_mat_f64(cmi, p, p));
    vals[6] = PROTECT(rm_to_r_mat_f64(ncmi, p, p));
    vals[7] = PROTECT(rm_to_r_mat_i32(krel, p, p));
    free(red); free(us); free(ur); free(syn); free(tmi); free(cmi); free(ncmi); free(krel);
    const char *names[8] = {
        "redundant", "unique_source", "unique_remainder", "synergistic",
        "total_mi", "cmi", "ncmi", "k_realized"
    };
    SEXP out = make_named_list(8, names, vals);
    UNPROTECT(8);
    return out;
}

/* =========================================================================
 * R native routine registration
 * ========================================================================= */

static const R_CallMethodDef CallEntries[] = {
    {"r_nthwise_version", (DL_FUNC)&r_nthwise_version, 0},
    {"r_lattice_single", (DL_FUNC)&r_lattice_single, 1},
    {"r_lattice_product", (DL_FUNC)&r_lattice_product, 2},
    {"r_lattice_mobius", (DL_FUNC)&r_lattice_mobius, 2},

    {"r_discrete_dist_new", (DL_FUNC)&r_discrete_dist_new, 2},
    {"r_discrete_construct_joint", (DL_FUNC)&r_discrete_construct_joint, 1},
    {"r_discrete_shannon_entropy", (DL_FUNC)&r_discrete_shannon_entropy, 1},
    {"r_discrete_conditional_entropy", (DL_FUNC)&r_discrete_conditional_entropy, 3},
    {"r_discrete_mutual_information", (DL_FUNC)&r_discrete_mutual_information, 3},
    {"r_discrete_conditional_mutual_information", (DL_FUNC)&r_discrete_conditional_mutual_information, 4},
    {"r_discrete_kl_divergence", (DL_FUNC)&r_discrete_kl_divergence, 2},
    {"r_discrete_total_correlation", (DL_FUNC)&r_discrete_total_correlation, 1},
    {"r_discrete_delta_k", (DL_FUNC)&r_discrete_delta_k, 2},
    {"r_discrete_s_information", (DL_FUNC)&r_discrete_s_information, 1},
    {"r_discrete_dual_total_correlation", (DL_FUNC)&r_discrete_dual_total_correlation, 1},
    {"r_discrete_o_information", (DL_FUNC)&r_discrete_o_information, 1},
    {"r_discrete_description_complexity", (DL_FUNC)&r_discrete_description_complexity, 1},
    {"r_discrete_co_information", (DL_FUNC)&r_discrete_co_information, 1},
    {"r_discrete_tse_complexity", (DL_FUNC)&r_discrete_tse_complexity, 3},
    {"r_discrete_connected_information", (DL_FUNC)&r_discrete_connected_information, 2},
    {"r_discrete_ped", (DL_FUNC)&r_discrete_ped, 2},
    {"r_discrete_pid", (DL_FUNC)&r_discrete_pid, 4},
    {"r_discrete_phiid", (DL_FUNC)&r_discrete_phiid, 4},
    {"r_discrete_gid", (DL_FUNC)&r_discrete_gid, 3},
    {"r_discrete_idep_pid", (DL_FUNC)&r_discrete_idep_pid, 4},
    {"r_discrete_lz_complexity", (DL_FUNC)&r_discrete_lz_complexity, 1},
    {"r_discrete_lz_mi", (DL_FUNC)&r_discrete_lz_mi, 2},
    {"r_discrete_miller_madow", (DL_FUNC)&r_discrete_miller_madow, 1},
    {"r_discrete_grassberger", (DL_FUNC)&r_discrete_grassberger, 1},
    {"r_discrete_chao_shen", (DL_FUNC)&r_discrete_chao_shen, 1},
    {"r_discrete_panzeri_treves_mi", (DL_FUNC)&r_discrete_panzeri_treves_mi, 3},

    {"r_gaussian_estimate_cov", (DL_FUNC)&r_gaussian_estimate_cov, 1},
    {"r_gaussian_cov_to_corr", (DL_FUNC)&r_gaussian_cov_to_corr, 1},
    {"r_gaussian_corr_to_mi", (DL_FUNC)&r_gaussian_corr_to_mi, 1},
    {"r_gaussian_copula", (DL_FUNC)&r_gaussian_copula, 1},
    {"r_gaussian_diff_ent", (DL_FUNC)&r_gaussian_diff_ent, 2},
    {"r_gaussian_local_diff_ent", (DL_FUNC)&r_gaussian_local_diff_ent, 3},
    {"r_gaussian_cond_ent", (DL_FUNC)&r_gaussian_cond_ent, 3},
    {"r_gaussian_mi", (DL_FUNC)&r_gaussian_mi, 3},
    {"r_gaussian_cmi", (DL_FUNC)&r_gaussian_cmi, 4},
    {"r_gaussian_kl", (DL_FUNC)&r_gaussian_kl, 4},
    {"r_gaussian_tc", (DL_FUNC)&r_gaussian_tc, 2},
    {"r_gaussian_delta_k", (DL_FUNC)&r_gaussian_delta_k, 3},
    {"r_gaussian_sinfo", (DL_FUNC)&r_gaussian_sinfo, 2},
    {"r_gaussian_dtc", (DL_FUNC)&r_gaussian_dtc, 2},
    {"r_gaussian_oinfo", (DL_FUNC)&r_gaussian_oinfo, 2},
    {"r_gaussian_desc", (DL_FUNC)&r_gaussian_desc, 2},
    {"r_gaussian_coinfo", (DL_FUNC)&r_gaussian_coinfo, 2},
    {"r_gaussian_tse", (DL_FUNC)&r_gaussian_tse, 3},
    {"r_gaussian_connected_info", (DL_FUNC)&r_gaussian_connected_info, 3},
    {"r_gaussian_ped", (DL_FUNC)&r_gaussian_ped, 3},
    {"r_gaussian_pid", (DL_FUNC)&r_gaussian_pid, 5},
    {"r_gaussian_phiid", (DL_FUNC)&r_gaussian_phiid, 5},
    {"r_gaussian_gid", (DL_FUNC)&r_gaussian_gid, 4},
    {"r_gaussian_idep_pid", (DL_FUNC)&r_gaussian_idep_pid, 5},
    {"r_gaussian_irreducible_synergy", (DL_FUNC)&r_gaussian_irreducible_synergy, 2},
    {"r_gaussian_sa", (DL_FUNC)&r_gaussian_sa, 10},

    {"r_knn_diff_ent", (DL_FUNC)&r_knn_diff_ent, 6},
    {"r_knn_cond_ent", (DL_FUNC)&r_knn_cond_ent, 5},
    {"r_knn_mi", (DL_FUNC)&r_knn_mi, 6},
    {"r_knn_cmi", (DL_FUNC)&r_knn_cmi, 6},
    {"r_knn_kl", (DL_FUNC)&r_knn_kl, 4},
    {"r_knn_tc", (DL_FUNC)&r_knn_tc, 4},
    {"r_knn_dtc", (DL_FUNC)&r_knn_dtc, 3},
    {"r_knn_sinfo", (DL_FUNC)&r_knn_sinfo, 3},
    {"r_knn_oinfo", (DL_FUNC)&r_knn_oinfo, 3},
    {"r_knn_desc", (DL_FUNC)&r_knn_desc, 3},
    {"r_knn_coinfo", (DL_FUNC)&r_knn_coinfo, 4},
    {"r_knn_ped", (DL_FUNC)&r_knn_ped, 4},
    {"r_knn_pid", (DL_FUNC)&r_knn_pid, 7},
    {"r_knn_phiid", (DL_FUNC)&r_knn_phiid, 7},
    {"r_knn_idep_pid", (DL_FUNC)&r_knn_idep_pid, 9},
    {"r_knn_sample_entropy", (DL_FUNC)&r_knn_sample_entropy, 6},
    {"r_knn_cross_sample_entropy", (DL_FUNC)&r_knn_cross_sample_entropy, 6},

    {"r_neural_flow_new", (DL_FUNC)&r_neural_flow_new, 5},
    {"r_neural_flow_fit", (DL_FUNC)&r_neural_flow_fit, 7},
    {"r_neural_flow_log_prob", (DL_FUNC)&r_neural_flow_log_prob, 3},
    {"r_neural_flow_evaluate", (DL_FUNC)&r_neural_flow_evaluate, 3},
    {"r_neural_flow_sample", (DL_FUNC)&r_neural_flow_sample, 4},
    {"r_neural_diff_ent", (DL_FUNC)&r_neural_diff_ent, 8},
    {"r_neural_mi", (DL_FUNC)&r_neural_mi, 9},
    {"r_neural_tc", (DL_FUNC)&r_neural_tc, 8},
    {"r_neural_oinfo", (DL_FUNC)&r_neural_oinfo, 8},
    {"r_neural_pid", (DL_FUNC)&r_neural_pid, 10},

    {"r_mixed_shannon_entropy", (DL_FUNC)&r_mixed_shannon_entropy, 4},
    {"r_mixed_cond_ent", (DL_FUNC)&r_mixed_cond_ent, 5},
    {"r_mixed_mi", (DL_FUNC)&r_mixed_mi, 4},
    {"r_mixed_cmi", (DL_FUNC)&r_mixed_cmi, 7},
    {"r_mixed_tc", (DL_FUNC)&r_mixed_tc, 5},
    {"r_mixed_dtc", (DL_FUNC)&r_mixed_dtc, 5},
    {"r_mixed_sinfo", (DL_FUNC)&r_mixed_sinfo, 5},
    {"r_mixed_oinfo", (DL_FUNC)&r_mixed_oinfo, 5},
    {"r_mixed_pid", (DL_FUNC)&r_mixed_pid, 7},
    {"r_mixed_idep_pid", (DL_FUNC)&r_mixed_idep_pid, 9},

    {"r_impact_fit_decay_curve", (DL_FUNC)&r_impact_fit_decay_curve, 4},
    {"r_impact_fit_decay_matrix", (DL_FUNC)&r_impact_fit_decay_matrix, 4},
    {"r_impact_node_roles", (DL_FUNC)&r_impact_node_roles, 2},
    {"r_impact_exact_markov_decay", (DL_FUNC)&r_impact_exact_markov_decay, 5},
    {"r_impact_exact_markov", (DL_FUNC)&r_impact_exact_markov, 7},
    {"r_impact_discrete_decay", (DL_FUNC)&r_impact_discrete_decay, 6},
    {"r_impact_discrete", (DL_FUNC)&r_impact_discrete, 8},
    {"r_impact_gaussian_decay", (DL_FUNC)&r_impact_gaussian_decay, 5},
    {"r_impact_gaussian", (DL_FUNC)&r_impact_gaussian, 7},

    {"r_epid_acib", (DL_FUNC)&r_epid_acib, 8},
    {"r_epid_cap_cardinality", (DL_FUNC)&r_epid_cap_cardinality, 2},
    {"r_epid_pair", (DL_FUNC)&r_epid_pair, 12},
    {"r_epid_network", (DL_FUNC)&r_epid_network, 9},

    {NULL, NULL, 0}
};

void R_init_nthwise(DllInfo *dll) {
    R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
}
