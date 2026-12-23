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
#include <stdio.h>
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

static double *r_arr3_to_rm_f64(SEXP a, size_t *out_d0, size_t *out_d1, size_t *out_d2) {
    SEXP dim = Rf_getAttrib(a, R_DimSymbol);
    if (dim == R_NilValue || Rf_length(dim) != 3) {
        Rf_error("nthwise: expected a 3D numeric array");
    }
    SEXP ad = PROTECT(Rf_coerceVector(a, REALSXP));
    size_t d0 = (size_t)INTEGER(dim)[0];
    size_t d1 = (size_t)INTEGER(dim)[1];
    size_t d2 = (size_t)INTEGER(dim)[2];
    double *buf = (double *)xmalloc(d0 * d1 * d2 * sizeof(double));
    const double *src = REAL(ad);
    for (size_t i = 0; i < d0; ++i) {
        for (size_t j = 0; j < d1; ++j) {
            for (size_t k = 0; k < d2; ++k) {
                buf[(i * d1 + j) * d2 + k] = src[i + d0 * (j + d1 * k)];
            }
        }
    }
    UNPROTECT(1);
    *out_d0 = d0;
    *out_d1 = d1;
    *out_d2 = d2;
    return buf;
}

static SEXP rm_to_r_arr3_f64(const double *buf, size_t d0, size_t d1, size_t d2) {
    SEXP out = PROTECT(Rf_alloc3DArray(REALSXP, (int)d0, (int)d1, (int)d2));
    double *dst = REAL(out);
    for (size_t i = 0; i < d0; ++i) {
        for (size_t j = 0; j < d1; ++j) {
            for (size_t k = 0; k < d2; ++k) {
                dst[i + d0 * (j + d1 * k)] = buf[(i * d1 + j) * d2 + k];
            }
        }
    }
    UNPROTECT(1);
    return out;
}

static double *r_list_of_arr3_to_rm4_f64(
    SEXP lst,
    size_t *out_nsnaps,
    size_t *out_d0,
    size_t *out_d1,
    size_t *out_d2
) {
    if (TYPEOF(lst) != VECSXP || Rf_length(lst) == 0) {
        Rf_error("nthwise: expected a non-empty list of 3D numeric arrays");
    }
    size_t nsnaps = (size_t)Rf_length(lst);
    size_t d0 = 0, d1 = 0, d2 = 0;
    double *first = r_arr3_to_rm_f64(VECTOR_ELT(lst, 0), &d0, &d1, &d2);
    size_t block = d0 * d1 * d2;
    double *buf = (double *)xmalloc(nsnaps * block * sizeof(double));
    memcpy(buf, first, block * sizeof(double));
    free(first);
    for (size_t s = 1; s < nsnaps; ++s) {
        size_t a0 = 0, a1 = 0, a2 = 0;
        double *item = r_arr3_to_rm_f64(VECTOR_ELT(lst, (R_xlen_t)s), &a0, &a1, &a2);
        if (a0 != d0 || a1 != d1 || a2 != d2) {
            free(item);
            free(buf);
            Rf_error("nthwise: all conditional 3D arrays must have identical dimensions");
        }
        memcpy(buf + s * block, item, block * sizeof(double));
        free(item);
    }
    *out_nsnaps = nsnaps;
    *out_d0 = d0;
    *out_d1 = d1;
    *out_d2 = d2;
    return buf;
}

static void r_parse_constraints(
    SEXP s_mc,
    size_t **out_flat,
    size_t **out_lens,
    size_t *out_n
) {
    if (s_mc == R_NilValue) {
        *out_flat = NULL;
        *out_lens = NULL;
        *out_n = 0;
        return;
    }
    if (TYPEOF(s_mc) != VECSXP) {
        Rf_error("nthwise: marginal_constraints must be a list of integer vectors");
    }
    size_t n = (size_t)Rf_length(s_mc);
    size_t *lens = (size_t *)xmalloc(n * sizeof(size_t));
    size_t total = 0;
    for (size_t i = 0; i < n; ++i) {
        lens[i] = (size_t)Rf_xlength(VECTOR_ELT(s_mc, (R_xlen_t)i));
        total += lens[i];
    }
    size_t *flat = (size_t *)xmalloc(total * sizeof(size_t));
    size_t pos = 0;
    for (size_t i = 0; i < n; ++i) {
        size_t gi_len = 0;
        size_t *gi = r_idx0(VECTOR_ELT(s_mc, (R_xlen_t)i), &gi_len);
        memcpy(flat + pos, gi, gi_len * sizeof(size_t));
        free(gi);
        pos += gi_len;
    }
    *out_flat = flat;
    *out_lens = lens;
    *out_n = n;
}

static void parse_neural_cfgs_vec(
    SEXP s_cfg,
    nthwise_flow_config_t *fc,
    nthwise_train_config_t *tc
) {
    SEXP cv = PROTECT(Rf_coerceVector(s_cfg, REALSXP));
    if (Rf_xlength(cv) != 6) {
        UNPROTECT(1);
        Rf_error("nthwise: internal neural config vector must have length 6");
    }
    const double *p = REAL(cv);
    *fc = nthwise_flow_config_default();
    fc->num_layers = (size_t)p[0];
    fc->hidden_features = (size_t)p[1];
    fc->seed = (uint64_t)p[5];
    *tc = nthwise_train_config_default();
    tc->batch_size = (size_t)p[2];
    tc->lr = p[3];
    tc->num_epochs = (size_t)p[4];
    tc->seed = (uint64_t)p[5];
    UNPROTECT(1);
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

static SEXP extract_partitioned_impact_and_free(nthwise_partitioned_impact_result_t *res) {
    size_t np = 0, nn = 0, nl = 0;
    nthwise_status_t st = nthwise_partitioned_impact_result_dims(res, &np, &nn, &nl);
    if (st != NTHWISE_OK) { nthwise_partitioned_impact_result_free(res); check_status(st); }
    int64_t *parts_c = (int64_t *)xmalloc(np * sizeof(int64_t));
    double *imp_rm = (double *)xmalloc(np * nn * sizeof(double));
    double *asym_rm = (double *)xmalloc(np * nn * sizeof(double));
    SEXP s_roles = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)nn));
    double *mi_rm = (double *)xmalloc(np * nn * nl * sizeof(double));
    double *fit_rm = (double *)xmalloc(np * nn * nl * sizeof(double));
    double *mse_rm = (double *)xmalloc(np * nn * sizeof(double));
    SEXP s_lags = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)nl));
    st = nthwise_partitioned_impact_result_copy(
        res, parts_c, imp_rm, asym_rm, REAL(s_roles), mi_rm, fit_rm, mse_rm, REAL(s_lags));
    nthwise_partitioned_impact_result_free(res);
    if (st != NTHWISE_OK) {
        free(parts_c); free(imp_rm); free(asym_rm); free(mi_rm); free(fit_rm); free(mse_rm);
        UNPROTECT(2);
        check_status(st);
    }
    SEXP s_parts = PROTECT(Rf_allocVector(INTSXP, (R_xlen_t)np));
    for (size_t i = 0; i < np; ++i) INTEGER(s_parts)[i] = (int)parts_c[i];
    SEXP s_imp = PROTECT(rm_to_r_mat_f64(imp_rm, np, nn));
    SEXP s_asym = PROTECT(rm_to_r_mat_f64(asym_rm, np, nn));
    SEXP s_mi = PROTECT(rm_to_r_arr3_f64(mi_rm, np, nn, nl));
    SEXP s_fit = PROTECT(rm_to_r_arr3_f64(fit_rm, np, nn, nl));
    SEXP s_mse = PROTECT(rm_to_r_mat_f64(mse_rm, np, nn));
    free(parts_c); free(imp_rm); free(asym_rm); free(mi_rm); free(fit_rm); free(mse_rm);
    const char *names[8] = {
        "partitions", "impact", "asymptotic", "roles", "mi_curves", "fitted_curves", "mse", "lags"
    };
    SEXP vals[8] = {s_parts, s_imp, s_asym, s_roles, s_mi, s_fit, s_mse, s_lags};
    SEXP out = make_named_list(8, names, vals);
    UNPROTECT(8);
    return out;
}

static SEXP extract_causal_impact_and_free(nthwise_causal_impact_result_t *res) {
    double imp = 0.0, asym = 0.0, mse = 0.0;
    size_t nl = 0, nn = 0, np = 0;
    nthwise_status_t st = nthwise_causal_impact_result_info(res, &imp, &asym, &mse, &nl, &nn, &np);
    if (st != NTHWISE_OK) { nthwise_causal_impact_result_free(res); check_status(st); }
    SEXP s_params = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)np));
    SEXP s_fitted = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)nl));
    double *kl_node_rm = (double *)xmalloc(nl * nn * sizeof(double));
    SEXP s_kl_tot = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)nl));
    st = nthwise_causal_impact_result_copy(res, REAL(s_params), REAL(s_fitted), kl_node_rm, REAL(s_kl_tot));
    nthwise_causal_impact_result_free(res);
    if (st != NTHWISE_OK) { free(kl_node_rm); UNPROTECT(3); check_status(st); }
    SEXP s_imp = PROTECT(Rf_ScalarReal(imp));
    SEXP s_asym = PROTECT(Rf_ScalarReal(asym));
    SEXP s_mse = PROTECT(Rf_ScalarReal(mse));
    SEXP s_kl_node = PROTECT(rm_to_r_mat_f64(kl_node_rm, nl, nn));
    free(kl_node_rm);
    const char *names[7] = {"impact", "asymptotic", "mse", "params", "fitted", "kl_per_node", "kl_total"};
    SEXP vals[7] = {s_imp, s_asym, s_mse, s_params, s_fitted, s_kl_node, s_kl_tot};
    SEXP out = make_named_list(7, names, vals);
    UNPROTECT(7);
    return out;
}

SEXP r_representational_complexity(SEXP s_avg, SEXP s_use_max) {
    SEXP nms = Rf_getAttrib(s_avg, R_NamesSymbol);
    if (nms == R_NilValue || TYPEOF(nms) != STRSXP) {
        Rf_error("nthwise: representational_complexity expects a named numeric vector of atoms");
    }
    SEXP vals = PROTECT(Rf_coerceVector(s_avg, REALSXP));
    size_t n = (size_t)Rf_xlength(vals);
    const char **labels = (const char **)xmalloc(n * sizeof(const char *));
    for (size_t i = 0; i < n; ++i) {
        labels[i] = CHAR(STRING_ELT(nms, (R_xlen_t)i));
    }
    double out = 0.0;
    nthwise_status_t st = nthwise_representational_complexity_from_labels(
        labels, REAL(vals), n, Rf_asLogical(s_use_max) != 0, &out);
    free(labels);
    UNPROTECT(1);
    check_status(st);
    return Rf_ScalarReal(out);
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
    if (Rf_isMatrix(s_totals)) {
        size_t nn = 0, ns = 0;
        double *in_rm = r_mat_to_rm_f64(s_totals, &nn, &ns);
        double *out_rm = (double *)xmalloc(nn * ns * sizeof(double));
        nthwise_status_t st = nthwise_lattice_mobius_vec(lat, in_rm, nn, ns, out_rm);
        free(in_rm);
        if (st != NTHWISE_OK) { free(out_rm); check_status(st); }
        SEXP out = rm_to_r_mat_f64(out_rm, nn, ns);
        free(out_rm);
        return out;
    }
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

SEXP r_discrete_alpha_synergistic_entropy(SEXP s_dist, SEXP s_alpha, SEXP s_ns, SEXP s_def, SEXP s_seed) {
    nthwise_discrete_dist_t *d = get_dist_ptr(s_dist);
    size_t nst = nthwise_discrete_dist_n_states(d);
    bool has_ns = (s_ns != R_NilValue);
    size_t ns = has_ns ? (size_t)Rf_asInteger(s_ns) : 0;
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)nst));
    nthwise_status_t st = nthwise_discrete_alpha_synergistic_entropy(
        d, (size_t)Rf_asInteger(s_alpha), has_ns, ns, CHAR(STRING_ELT(s_def, 0)),
        (uint64_t)Rf_asInteger(s_seed), &avg, REAL(loc));
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

static SEXP discrete_spectra_unary(
    SEXP s_dist, SEXP s_ns, SEXP s_def, SEXP s_seed,
    nthwise_status_t (*fn)(const nthwise_discrete_dist_t *, bool, size_t, const char *, uint64_t, double *, double *)
) {
    nthwise_discrete_dist_t *d = get_dist_ptr(s_dist);
    size_t nst = nthwise_discrete_dist_n_states(d);
    size_t nv = nthwise_discrete_dist_n_vars(d);
    bool has_ns = (s_ns != R_NilValue);
    size_t ns = has_ns ? (size_t)Rf_asInteger(s_ns) : 0;
    SEXP s_avg = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)nv));
    double *loc_rm = (double *)xmalloc(nst * nv * sizeof(double));
    nthwise_status_t st = fn(d, has_ns, ns, CHAR(STRING_ELT(s_def, 0)), (uint64_t)Rf_asInteger(s_seed), REAL(s_avg), loc_rm);
    if (st != NTHWISE_OK) { free(loc_rm); UNPROTECT(1); check_status(st); }
    SEXP s_loc = PROTECT(rm_to_r_mat_f64(loc_rm, nst, nv));
    free(loc_rm);
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {s_loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_discrete_partial_entropy_spectra(SEXP d, SEXP ns, SEXP def, SEXP seed) {
    return discrete_spectra_unary(d, ns, def, seed, nthwise_discrete_partial_entropy_spectra);
}

SEXP r_discrete_partial_tc_spectra(SEXP d, SEXP ns, SEXP def, SEXP seed) {
    return discrete_spectra_unary(d, ns, def, seed, nthwise_discrete_partial_tc_spectra);
}

SEXP r_discrete_partial_kl_spectra(SEXP s_post, SEXP s_prior, SEXP s_ns, SEXP s_def, SEXP s_seed) {
    nthwise_discrete_dist_t *p = get_dist_ptr(s_post);
    nthwise_discrete_dist_t *q = get_dist_ptr(s_prior);
    size_t nst = nthwise_discrete_dist_n_states(p);
    size_t nv = nthwise_discrete_dist_n_vars(p);
    bool has_ns = (s_ns != R_NilValue);
    size_t ns = has_ns ? (size_t)Rf_asInteger(s_ns) : 0;
    SEXP s_avg = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)nv));
    double *loc_rm = (double *)xmalloc(nst * nv * sizeof(double));
    nthwise_status_t st = nthwise_discrete_partial_kl_spectra(
        p, q, has_ns, ns, CHAR(STRING_ELT(s_def, 0)), (uint64_t)Rf_asInteger(s_seed), REAL(s_avg), loc_rm);
    if (st != NTHWISE_OK) { free(loc_rm); UNPROTECT(1); check_status(st); }
    SEXP s_loc = PROTECT(rm_to_r_mat_f64(loc_rm, nst, nv));
    free(loc_rm);
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {s_loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_discrete_partial_info_spectra(SEXP s_inp, SEXP s_tgt, SEXP s_dist, SEXP s_ns, SEXP s_def, SEXP s_seed) {
    nthwise_discrete_dist_t *d = get_dist_ptr(s_dist);
    size_t ni = 0, nt = 0;
    size_t *inp = r_idx0(s_inp, &ni);
    size_t *tgt = r_idx0(s_tgt, &nt);
    bool has_ns = (s_ns != R_NilValue);
    size_t ns = has_ns ? (size_t)Rf_asInteger(s_ns) : 0;
    SEXP out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ni));
    nthwise_status_t st = nthwise_discrete_partial_info_spectra(
        d, inp, ni, tgt, nt, has_ns, ns, CHAR(STRING_ELT(s_def, 0)), (uint64_t)Rf_asInteger(s_seed), REAL(out));
    free(inp); free(tgt);
    UNPROTECT(1);
    check_status(st);
    return out;
}

SEXP r_discrete_cond_lz_complexity(SEXP s_x, SEXP s_y) {
    SEXP sx = PROTECT(Rf_coerceVector(s_x, INTSXP));
    SEXP sy = PROTECT(Rf_coerceVector(s_y, INTSXP));
    size_t n = (size_t)Rf_xlength(sx);
    if ((size_t)Rf_xlength(sy) != n) { UNPROTECT(2); Rf_error("nthwise: x and y must have identical length"); }
    uint64_t *bx = (uint64_t *)xmalloc(n * sizeof(uint64_t));
    uint64_t *by = (uint64_t *)xmalloc(n * sizeof(uint64_t));
    const int *px = INTEGER(sx), *py = INTEGER(sy);
    for (size_t i = 0; i < n; ++i) { bx[i] = (uint64_t)px[i]; by[i] = (uint64_t)py[i]; }
    double val = 0.0;
    nthwise_status_t st = nthwise_discrete_conditional_lz_complexity(bx, by, n, &val);
    free(bx); free(by);
    UNPROTECT(2);
    check_status(st);
    return Rf_ScalarReal(val);
}

SEXP r_discrete_cross_lz_complexity(SEXP s_x, SEXP s_y, SEXP s_method) {
    SEXP sx = PROTECT(Rf_coerceVector(s_x, INTSXP));
    SEXP sy = PROTECT(Rf_coerceVector(s_y, INTSXP));
    size_t nx = (size_t)Rf_xlength(sx), ny = (size_t)Rf_xlength(sy);
    uint64_t *bx = (uint64_t *)xmalloc(nx * sizeof(uint64_t));
    uint64_t *by = (uint64_t *)xmalloc(ny * sizeof(uint64_t));
    const int *px = INTEGER(sx), *py = INTEGER(sy);
    for (size_t i = 0; i < nx; ++i) bx[i] = (uint64_t)px[i];
    for (size_t i = 0; i < ny; ++i) by[i] = (uint64_t)py[i];
    double val = 0.0;
    nthwise_status_t st = nthwise_discrete_cross_lz_complexity(bx, nx, by, ny, CHAR(STRING_ELT(s_method, 0)), &val);
    free(bx); free(by);
    UNPROTECT(2);
    check_status(st);
    return Rf_ScalarReal(val);
}

SEXP r_discrete_lz_tc(SEXP d) { return discrete_bias_ent(d, nthwise_discrete_lz_total_correlation); }
SEXP r_discrete_lz_dtc(SEXP d) { return discrete_bias_ent(d, nthwise_discrete_lz_dual_total_correlation); }
SEXP r_discrete_lz_sinfo(SEXP d) { return discrete_bias_ent(d, nthwise_discrete_lz_s_information); }
SEXP r_discrete_lz_oinfo(SEXP d) { return discrete_bias_ent(d, nthwise_discrete_lz_o_information); }

SEXP r_discrete_lz_delta_k(SEXP s_k, SEXP s_data) {
    size_t nv = 0, ns = 0;
    int64_t *rm = r_mat_to_rm_i64(s_data, &nv, &ns);
    double val = 0.0;
    nthwise_status_t st = nthwise_discrete_lz_delta_k((int64_t)Rf_asInteger(s_k), rm, nv, ns, &val);
    free(rm);
    check_status(st);
    return Rf_ScalarReal(val);
}

SEXP r_discrete_maxent_dist(SEXP s_dist, SEXP s_mc, SEXP s_order, SEXP s_max_iters, SEXP s_tol) {
    nthwise_discrete_dist_t *d = get_dist_ptr(s_dist);
    size_t *cflat = NULL, *clens = NULL, nc = 0;
    r_parse_constraints(s_mc, &cflat, &clens, &nc);
    bool has_ord = (s_order != R_NilValue);
    size_t ord = has_ord ? (size_t)Rf_asInteger(s_order) : 0;
    nthwise_discrete_dist_t *out_d = NULL;
    nthwise_status_t st = nthwise_discrete_maxent_dist(
        d, cflat, clens, nc, has_ord, ord, (size_t)Rf_asInteger(s_max_iters), Rf_asReal(s_tol), &out_d);
    free(cflat); free(clens);
    check_status(st);
    SEXP ptr = PROTECT(R_MakeExternalPtr(out_d, R_NilValue, R_NilValue));
    R_RegisterCFinalizerEx(ptr, discrete_dist_finalizer, TRUE);
    UNPROTECT(1);
    return ptr;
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
SEXP r_gaussian_neg_oinfo(SEXP c, SEXP i) { return gauss_cov_scalar(c, i, nthwise_gaussian_neg_o_information); }
SEXP r_gaussian_desc(SEXP c, SEXP i) { return gauss_cov_scalar(c, i, nthwise_gaussian_description_complexity); }
SEXP r_gaussian_coinfo(SEXP c, SEXP i) { return gauss_cov_scalar(c, i, nthwise_gaussian_co_information); }

static SEXP gauss_local_multi(
    SEXP s_data, SEXP s_cov, SEXP s_idxs,
    nthwise_status_t (*fn)(const double *, size_t, size_t, const double *, const size_t *, size_t, double *)
) {
    size_t nv = 0, ns = 0, ni = 0, cr = 0, cc = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    double *cb = (s_cov == R_NilValue) ? NULL : r_mat_to_rm_f64(s_cov, &cr, &cc);
    size_t *id = r_idx0(s_idxs, &ni);
    SEXP out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns));
    nthwise_status_t st = fn(db, nv, ns, cb, id, ni, REAL(out));
    free(db); free(cb); free(id);
    UNPROTECT(1);
    check_status(st);
    return out;
}

SEXP r_gaussian_local_diff_ent(SEXP d, SEXP c, SEXP i) { return gauss_local_multi(d, c, i, nthwise_gaussian_local_differential_entropy); }
SEXP r_gaussian_local_tc(SEXP d, SEXP c, SEXP i) { return gauss_local_multi(d, c, i, nthwise_gaussian_local_total_correlation); }
SEXP r_gaussian_local_sinfo(SEXP d, SEXP c, SEXP i) { return gauss_local_multi(d, c, i, nthwise_gaussian_local_s_information); }
SEXP r_gaussian_local_dtc(SEXP d, SEXP c, SEXP i) { return gauss_local_multi(d, c, i, nthwise_gaussian_local_dual_total_correlation); }
SEXP r_gaussian_local_oinfo(SEXP d, SEXP c, SEXP i) { return gauss_local_multi(d, c, i, nthwise_gaussian_local_o_information); }
SEXP r_gaussian_local_desc(SEXP d, SEXP c, SEXP i) { return gauss_local_multi(d, c, i, nthwise_gaussian_local_description_complexity); }
SEXP r_gaussian_local_coinfo(SEXP d, SEXP c, SEXP i) { return gauss_local_multi(d, c, i, nthwise_gaussian_local_co_information); }

SEXP r_gaussian_local_delta_k(SEXP s_k, SEXP s_data, SEXP s_cov, SEXP s_idxs) {
    size_t nv = 0, ns = 0, ni = 0, cr = 0, cc = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    double *cb = (s_cov == R_NilValue) ? NULL : r_mat_to_rm_f64(s_cov, &cr, &cc);
    size_t *id = r_idx0(s_idxs, &ni);
    SEXP out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns));
    nthwise_status_t st = nthwise_gaussian_local_delta_k(
        (int64_t)Rf_asInteger(s_k), db, nv, ns, cb, id, ni, REAL(out));
    free(db); free(cb); free(id);
    UNPROTECT(1);
    check_status(st);
    return out;
}

SEXP r_gaussian_local_cond_ent(SEXP s_x, SEXP s_y, SEXP s_data, SEXP s_cov) {
    size_t nv = 0, ns = 0, nx = 0, ny = 0, cr = 0, cc = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    double *cb = (s_cov == R_NilValue) ? NULL : r_mat_to_rm_f64(s_cov, &cr, &cc);
    size_t *ix = r_idx0(s_x, &nx);
    size_t *iy = r_idx0(s_y, &ny);
    SEXP out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns));
    nthwise_status_t st = nthwise_gaussian_local_conditional_entropy(db, nv, ns, cb, ix, nx, iy, ny, REAL(out));
    free(db); free(cb); free(ix); free(iy);
    UNPROTECT(1);
    check_status(st);
    return out;
}

SEXP r_gaussian_local_mi(SEXP s_x, SEXP s_y, SEXP s_data, SEXP s_cov) {
    size_t nv = 0, ns = 0, nx = 0, ny = 0, cr = 0, cc = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    double *cb = (s_cov == R_NilValue) ? NULL : r_mat_to_rm_f64(s_cov, &cr, &cc);
    size_t *ix = r_idx0(s_x, &nx);
    size_t *iy = r_idx0(s_y, &ny);
    SEXP out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns));
    nthwise_status_t st = nthwise_gaussian_local_mutual_information(db, nv, ns, cb, ix, nx, iy, ny, REAL(out));
    free(db); free(cb); free(ix); free(iy);
    UNPROTECT(1);
    check_status(st);
    return out;
}

SEXP r_gaussian_local_cmi(SEXP s_x, SEXP s_y, SEXP s_z, SEXP s_data, SEXP s_cov) {
    size_t nv = 0, ns = 0, nx = 0, ny = 0, nz = 0, cr = 0, cc = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    double *cb = (s_cov == R_NilValue) ? NULL : r_mat_to_rm_f64(s_cov, &cr, &cc);
    size_t *ix = r_idx0(s_x, &nx);
    size_t *iy = r_idx0(s_y, &ny);
    size_t *iz = r_idx0(s_z, &nz);
    SEXP out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns));
    nthwise_status_t st = nthwise_gaussian_local_conditional_mutual_information(db, nv, ns, cb, ix, nx, iy, ny, iz, nz, REAL(out));
    free(db); free(cb); free(ix); free(iy); free(iz);
    UNPROTECT(1);
    check_status(st);
    return out;
}

SEXP r_gaussian_local_kl(SEXP s_cp, SEXP s_cq, SEXP s_data) {
    size_t nv = 0, ns = 0, r1 = 0, c1 = 0, r2 = 0, c2 = 0;
    double *cp = r_mat_to_rm_f64(s_cp, &r1, &c1);
    double *cq = r_mat_to_rm_f64(s_cq, &r2, &c2);
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    SEXP out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns));
    nthwise_status_t st = nthwise_gaussian_local_kl_divergence(cp, cq, db, nv, ns, REAL(out));
    free(cp); free(cq); free(db);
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

SEXP r_gaussian_alpha_synergistic_entropy(SEXP s_data, SEXP s_alpha, SEXP s_cov, SEXP s_idxs, SEXP s_ns, SEXP s_def, SEXP s_seed) {
    size_t nv = 0, ns = 0, ni = 0, cr = 0, cc = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    double *cb = (s_cov == R_NilValue) ? NULL : r_mat_to_rm_f64(s_cov, &cr, &cc);
    size_t *id = r_idx0(s_idxs, &ni);
    bool has_ns = (s_ns != R_NilValue);
    size_t n_mc = has_ns ? (size_t)Rf_asInteger(s_ns) : 0;
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns));
    nthwise_status_t st = nthwise_gaussian_alpha_synergistic_entropy(
        db, nv, ns, cb, id, ni, (size_t)Rf_asInteger(s_alpha), has_ns, n_mc,
        CHAR(STRING_ELT(s_def, 0)), (uint64_t)Rf_asInteger(s_seed), &avg, REAL(loc));
    free(db); free(cb); free(id);
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

static SEXP gauss_spectra_unary(
    SEXP s_data, SEXP s_cov, SEXP s_idxs, SEXP s_ns, SEXP s_def, SEXP s_seed,
    nthwise_status_t (*fn)(const double *, size_t, size_t, const double *, const size_t *, size_t, bool, size_t, const char *, uint64_t, double *, double *)
) {
    size_t nv = 0, ns = 0, ni = 0, cr = 0, cc = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    double *cb = (s_cov == R_NilValue) ? NULL : r_mat_to_rm_f64(s_cov, &cr, &cc);
    size_t *id = r_idx0(s_idxs, &ni);
    size_t d = (s_idxs == R_NilValue) ? nv : ni;
    bool has_ns = (s_ns != R_NilValue);
    size_t n_mc = has_ns ? (size_t)Rf_asInteger(s_ns) : 0;
    SEXP s_avg = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)d));
    double *loc_rm = (double *)xmalloc(d * ns * sizeof(double));
    nthwise_status_t st = fn(db, nv, ns, cb, id, ni, has_ns, n_mc, CHAR(STRING_ELT(s_def, 0)), (uint64_t)Rf_asInteger(s_seed), REAL(s_avg), loc_rm);
    free(db); free(cb); free(id);
    if (st != NTHWISE_OK) { free(loc_rm); UNPROTECT(1); check_status(st); }
    SEXP s_loc = PROTECT(rm_to_r_mat_f64(loc_rm, d, ns));
    free(loc_rm);
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {s_loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_gaussian_partial_entropy_spectra(SEXP d, SEXP c, SEXP i, SEXP ns, SEXP def, SEXP seed) {
    return gauss_spectra_unary(d, c, i, ns, def, seed, nthwise_gaussian_partial_entropy_spectra);
}

SEXP r_gaussian_partial_tc_spectra(SEXP d, SEXP c, SEXP i, SEXP ns, SEXP def, SEXP seed) {
    return gauss_spectra_unary(d, c, i, ns, def, seed, nthwise_gaussian_partial_tc_spectra);
}

SEXP r_gaussian_partial_kl_spectra(SEXP s_data, SEXP s_cp, SEXP s_cq, SEXP s_idxs, SEXP s_ns, SEXP s_def, SEXP s_seed) {
    size_t nv = 0, ns = 0, ni = 0, r1 = 0, c1 = 0, r2 = 0, c2 = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    double *cp = r_mat_to_rm_f64(s_cp, &r1, &c1);
    double *cq = r_mat_to_rm_f64(s_cq, &r2, &c2);
    size_t *id = r_idx0(s_idxs, &ni);
    size_t d = (s_idxs == R_NilValue) ? nv : ni;
    bool has_ns = (s_ns != R_NilValue);
    size_t n_mc = has_ns ? (size_t)Rf_asInteger(s_ns) : 0;
    SEXP s_avg = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)d));
    double *loc_rm = (double *)xmalloc(d * ns * sizeof(double));
    nthwise_status_t st = nthwise_gaussian_partial_kl_spectra(
        db, nv, ns, cp, cq, id, ni, has_ns, n_mc, CHAR(STRING_ELT(s_def, 0)),
        (uint64_t)Rf_asInteger(s_seed), REAL(s_avg), loc_rm);
    free(db); free(cp); free(cq); free(id);
    if (st != NTHWISE_OK) { free(loc_rm); UNPROTECT(1); check_status(st); }
    SEXP s_loc = PROTECT(rm_to_r_mat_f64(loc_rm, d, ns));
    free(loc_rm);
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {s_loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_gaussian_partial_info_spectra(SEXP s_inp, SEXP s_tgt, SEXP s_data, SEXP s_cov, SEXP s_ns, SEXP s_def, SEXP s_seed) {
    size_t nv = 0, ns = 0, ni = 0, nt = 0, cr = 0, cc = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    double *cb = (s_cov == R_NilValue) ? NULL : r_mat_to_rm_f64(s_cov, &cr, &cc);
    size_t *inp = r_idx0(s_inp, &ni);
    size_t *tgt = r_idx0(s_tgt, &nt);
    bool has_ns = (s_ns != R_NilValue);
    size_t n_mc = has_ns ? (size_t)Rf_asInteger(s_ns) : 0;
    SEXP s_avg = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ni));
    double *loc_rm = (double *)xmalloc(ni * ns * sizeof(double));
    nthwise_status_t st = nthwise_gaussian_partial_info_spectra(
        inp, ni, tgt, nt, db, nv, ns, cb, has_ns, n_mc, CHAR(STRING_ELT(s_def, 0)),
        (uint64_t)Rf_asInteger(s_seed), REAL(s_avg), loc_rm);
    free(db); free(cb); free(inp); free(tgt);
    if (st != NTHWISE_OK) { free(loc_rm); UNPROTECT(1); check_status(st); }
    SEXP s_loc = PROTECT(rm_to_r_mat_f64(loc_rm, ni, ns));
    free(loc_rm);
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {s_loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_gaussian_fftfreqs_hz(SEXP s_nperseg, SEXP s_fs) {
    size_t n = (size_t)Rf_asInteger(s_nperseg);
    SEXP out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)n));
    nthwise_status_t st = nthwise_gaussian_fftfreqs_hz(n, Rf_asReal(s_fs), REAL(out));
    UNPROTECT(1);
    check_status(st);
    return out;
}

SEXP r_gaussian_construct_csd_tensor(SEXP s_idxs, SEXP s_data, SEXP s_fs, SEXP s_nperseg) {
    size_t nv = 0, ns = 0, ni = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    size_t *id = r_idx0(s_idxs, &ni);
    nthwise_csd_result_t *res = NULL;
    nthwise_status_t st = nthwise_gaussian_construct_csd_tensor(
        id, ni, db, nv, ns, Rf_asReal(s_fs), (size_t)Rf_asInteger(s_nperseg), &res);
    free(db); free(id);
    check_status(st);
    size_t d = 0, nf = 0;
    st = nthwise_csd_result_dims(res, &d, &nf);
    if (st != NTHWISE_OK) { nthwise_csd_result_free(res); check_status(st); }
    double *re_rm = (double *)xmalloc(d * d * nf * sizeof(double));
    double *im_rm = (double *)xmalloc(d * d * nf * sizeof(double));
    SEXP s_omega = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)nf));
    st = nthwise_csd_result_copy(res, re_rm, im_rm, REAL(s_omega));
    nthwise_csd_result_free(res);
    if (st != NTHWISE_OK) { free(re_rm); free(im_rm); UNPROTECT(1); check_status(st); }
    SEXP s_re = PROTECT(rm_to_r_arr3_f64(re_rm, d, d, nf));
    SEXP s_im = PROTECT(rm_to_r_arr3_f64(im_rm, d, d, nf));
    free(re_rm); free(im_rm);
    const char *names[3] = {"csd_real", "csd_imag", "omega"};
    SEXP vals[3] = {s_re, s_im, s_omega};
    SEXP out = make_named_list(3, names, vals);
    UNPROTECT(3);
    return out;
}

static SEXP gauss_rate_unary(
    SEXP s_idxs, SEXP s_data, SEXP s_fs, SEXP s_nperseg,
    nthwise_status_t (*fn)(const size_t *, size_t, const double *, size_t, size_t, double, size_t, double *, double *, size_t *)
) {
    size_t nv = 0, ns = 0, ni = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    size_t *id = r_idx0(s_idxs, &ni);
    size_t nperseg = (size_t)Rf_asInteger(s_nperseg);
    size_t cap = nperseg < ns ? nperseg : ns;
    double *spec_buf = (double *)xmalloc(cap * sizeof(double));
    double avg = 0.0;
    size_t nf = 0;
    nthwise_status_t st = fn(id, ni, db, nv, ns, Rf_asReal(s_fs), nperseg, &avg, spec_buf, &nf);
    free(db); free(id);
    if (st != NTHWISE_OK) { free(spec_buf); check_status(st); }
    SEXP s_spec = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)nf));
    memcpy(REAL(s_spec), spec_buf, nf * sizeof(double));
    free(spec_buf);
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"spectral", "avg"};
    SEXP vals[2] = {s_spec, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_gaussian_diff_ent_rate(SEXP i, SEXP d, SEXP f, SEXP n) { return gauss_rate_unary(i, d, f, n, nthwise_gaussian_differential_entropy_rate); }
SEXP r_gaussian_tc_rate(SEXP i, SEXP d, SEXP f, SEXP n) { return gauss_rate_unary(i, d, f, n, nthwise_gaussian_total_correlation_rate); }
SEXP r_gaussian_dtc_rate(SEXP i, SEXP d, SEXP f, SEXP n) { return gauss_rate_unary(i, d, f, n, nthwise_gaussian_dual_total_correlation_rate); }
SEXP r_gaussian_sinfo_rate(SEXP i, SEXP d, SEXP f, SEXP n) { return gauss_rate_unary(i, d, f, n, nthwise_gaussian_s_information_rate); }
SEXP r_gaussian_oinfo_rate(SEXP i, SEXP d, SEXP f, SEXP n) { return gauss_rate_unary(i, d, f, n, nthwise_gaussian_o_information_rate); }

SEXP r_gaussian_mi_rate(SEXP s_x, SEXP s_y, SEXP s_data, SEXP s_fs, SEXP s_nperseg) {
    size_t nv = 0, ns = 0, nx = 0, ny = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    size_t *ix = r_idx0(s_x, &nx);
    size_t *iy = r_idx0(s_y, &ny);
    size_t nperseg = (size_t)Rf_asInteger(s_nperseg);
    size_t cap = nperseg < ns ? nperseg : ns;
    double *spec_buf = (double *)xmalloc(cap * sizeof(double));
    double avg = 0.0;
    size_t nf = 0;
    nthwise_status_t st = nthwise_gaussian_mutual_information_rate(
        ix, nx, iy, ny, db, nv, ns, Rf_asReal(s_fs), nperseg, &avg, spec_buf, &nf);
    free(db); free(ix); free(iy);
    if (st != NTHWISE_OK) { free(spec_buf); check_status(st); }
    SEXP s_spec = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)nf));
    memcpy(REAL(s_spec), spec_buf, nf * sizeof(double));
    free(spec_buf);
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"spectral", "avg"};
    SEXP vals[2] = {s_spec, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_gaussian_k_wms_rate(SEXP s_idxs, SEXP s_k, SEXP s_data, SEXP s_fs, SEXP s_nperseg) {
    size_t nv = 0, ns = 0, ni = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    size_t *id = r_idx0(s_idxs, &ni);
    size_t nperseg = (size_t)Rf_asInteger(s_nperseg);
    size_t cap = nperseg < ns ? nperseg : ns;
    double *spec_buf = (double *)xmalloc(cap * sizeof(double));
    double avg = 0.0;
    size_t nf = 0;
    nthwise_status_t st = nthwise_gaussian_k_wms_rate(
        id, ni, (int64_t)Rf_asInteger(s_k), db, nv, ns, Rf_asReal(s_fs), nperseg, &avg, spec_buf, &nf);
    free(db); free(id);
    if (st != NTHWISE_OK) { free(spec_buf); check_status(st); }
    SEXP s_spec = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)nf));
    memcpy(REAL(s_spec), spec_buf, nf * sizeof(double));
    free(spec_buf);
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"spectral", "avg"};
    SEXP vals[2] = {s_spec, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_gaussian_maxent_cov(SEXP s_cov, SEXP s_mc, SEXP s_order, SEXP s_max_iters, SEXP s_tol) {
    size_t nr = 0, nc_cov = 0;
    double *cb = r_mat_to_rm_f64(s_cov, &nr, &nc_cov);
    if (nr != nc_cov) { free(cb); Rf_error("cov must be square"); }
    size_t *cflat = NULL, *clens = NULL, nc = 0;
    r_parse_constraints(s_mc, &cflat, &clens, &nc);
    bool has_ord = (s_order != R_NilValue);
    size_t ord = has_ord ? (size_t)Rf_asInteger(s_order) : 0;
    double *out_rm = (double *)xmalloc(nr * nr * sizeof(double));
    nthwise_status_t st = nthwise_gaussian_maxent_covariance(
        cb, nr, cflat, clens, nc, has_ord, ord, (size_t)Rf_asInteger(s_max_iters), Rf_asReal(s_tol), out_rm);
    free(cb); free(cflat); free(clens);
    if (st != NTHWISE_OK) { free(out_rm); check_status(st); }
    SEXP out = rm_to_r_mat_f64(out_rm, nr, nr);
    free(out_rm);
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

SEXP r_knn_tse(SEXP s_data, SEXP s_k, SEXP s_ns, SEXP s_idxs, SEXP s_alg, SEXP s_seed) {
    size_t nv = 0, ns = 0, ni = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    size_t *id = r_idx0(s_idxs, &ni);
    double val = 0.0;
    nthwise_status_t st = nthwise_knn_tse_complexity(
        db, nv, ns, (size_t)Rf_asInteger(s_k), (size_t)Rf_asInteger(s_ns), id, ni,
        (size_t)Rf_asInteger(s_alg), (uint64_t)Rf_asInteger(s_seed), &val);
    free(db); free(id);
    check_status(st);
    return Rf_ScalarReal(val);
}

SEXP r_knn_connected_info(SEXP s_data, SEXP s_k, SEXP s_idxs, SEXP s_mo, SEXP s_bins) {
    size_t nv = 0, ns = 0, ni = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    size_t *id = r_idx0(s_idxs, &ni);
    size_t d = (s_idxs == R_NilValue) ? nv : ni;
    bool has_mo = (s_mo != R_NilValue);
    size_t mo = has_mo ? (size_t)Rf_asInteger(s_mo) : d;
    bool has_b = (s_bins != R_NilValue);
    size_t nb = has_b ? (size_t)Rf_asInteger(s_bins) : 0;
    size_t cap = mo > 1 ? mo - 1 : 0;
    double *buf = (double *)xmalloc(cap * sizeof(double));
    size_t out_len = 0;
    nthwise_status_t st = nthwise_knn_connected_information(
        db, nv, ns, (size_t)Rf_asInteger(s_k), id, ni, has_mo, mo, has_b, nb, cap ? buf : NULL, &out_len);
    free(db); free(id);
    if (st != NTHWISE_OK) { free(buf); check_status(st); }
    SEXP out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)out_len));
    memcpy(REAL(out), buf, out_len * sizeof(double));
    free(buf);
    UNPROTECT(1);
    return out;
}

SEXP r_knn_local_precompute_sources(SEXP s_data, SEXP s_k, SEXP s_p) {
    size_t nv = 0, ns = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    if (nv == 0 || nv > 20) { free(db); Rf_error("nthwise: n_vars must be in 1..20"); }
    size_t n_sub = ((size_t)1 << nv) - 1;
    double *out_rm = (double *)xmalloc(n_sub * ns * sizeof(double));
    nthwise_status_t st = nthwise_knn_local_precompute_sources(
        db, nv, ns, (size_t)Rf_asInteger(s_k), Rf_asReal(s_p), out_rm);
    free(db);
    if (st != NTHWISE_OK) { free(out_rm); check_status(st); }
    SEXP lst = PROTECT(Rf_allocVector(VECSXP, (R_xlen_t)n_sub));
    SEXP nms = PROTECT(Rf_allocVector(STRSXP, (R_xlen_t)n_sub));
    char keybuf[128];
    for (size_t mask = 1; mask <= n_sub; ++mask) {
        size_t pos = 0;
        for (size_t i = 0; i < nv; ++i) {
            if ((mask >> i) & 1u) {
                pos += (size_t)snprintf(keybuf + pos, sizeof(keybuf) - pos, pos == 0 ? "%zu" : ",%zu", i + 1);
            }
        }
        SET_STRING_ELT(nms, (R_xlen_t)(mask - 1), Rf_mkChar(keybuf));
        SEXP v = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns));
        memcpy(REAL(v), out_rm + (mask - 1) * ns, ns * sizeof(double));
        SET_VECTOR_ELT(lst, (R_xlen_t)(mask - 1), v);
        UNPROTECT(1);
    }
    free(out_rm);
    Rf_setAttrib(lst, R_NamesSymbol, nms);
    UNPROTECT(2);
    return lst;
}

SEXP r_knn_gid(SEXP s_inp, SEXP s_post, SEXP s_prior, SEXP s_k, SEXP s_p) {
    size_t nv1 = 0, npost = 0, nv2 = 0, nprior = 0, ni = 0;
    double *pb = r_mat_to_rm_f64(s_post, &nv1, &npost);
    double *qb = r_mat_to_rm_f64(s_prior, &nv2, &nprior);
    if (nv1 != nv2) { free(pb); free(qb); Rf_error("posterior and prior must have identical nrow"); }
    size_t *inp = r_idx0(s_inp, &ni);
    nthwise_decomp_result_t *res = NULL;
    nthwise_status_t st = nthwise_knn_gid(
        inp, ni, pb, nv1, npost, qb, nprior, (size_t)Rf_asInteger(s_k), Rf_asReal(s_p), &res);
    free(pb); free(qb); free(inp);
    check_status(st);
    return extract_decomp_and_free(res);
}

SEXP r_knn_alpha_synergistic_entropy(SEXP s_data, SEXP s_alpha, SEXP s_k, SEXP s_idxs, SEXP s_ns, SEXP s_def, SEXP s_p, SEXP s_seed) {
    size_t nv = 0, ns = 0, ni = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    size_t *id = r_idx0(s_idxs, &ni);
    bool has_ns = (s_ns != R_NilValue);
    size_t n_mc = has_ns ? (size_t)Rf_asInteger(s_ns) : 0;
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns));
    nthwise_status_t st = nthwise_knn_alpha_synergistic_entropy(
        db, nv, ns, (size_t)Rf_asInteger(s_k), id, ni, (size_t)Rf_asInteger(s_alpha),
        has_ns, n_mc, CHAR(STRING_ELT(s_def, 0)), Rf_asReal(s_p), (uint64_t)Rf_asInteger(s_seed), &avg, REAL(loc));
    free(db); free(id);
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

static SEXP knn_spectra_unary(
    SEXP s_data, SEXP s_k, SEXP s_idxs, SEXP s_ns, SEXP s_def, SEXP s_p, SEXP s_seed,
    nthwise_status_t (*fn)(const double *, size_t, size_t, size_t, const size_t *, size_t, bool, size_t, const char *, double, uint64_t, double *, double *)
) {
    size_t nv = 0, ns = 0, ni = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    size_t *id = r_idx0(s_idxs, &ni);
    size_t d = (s_idxs == R_NilValue) ? nv : ni;
    bool has_ns = (s_ns != R_NilValue);
    size_t n_mc = has_ns ? (size_t)Rf_asInteger(s_ns) : 0;
    SEXP s_avg = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)d));
    double *loc_rm = (double *)xmalloc(d * ns * sizeof(double));
    nthwise_status_t st = fn(db, nv, ns, (size_t)Rf_asInteger(s_k), id, ni, has_ns, n_mc, CHAR(STRING_ELT(s_def, 0)), Rf_asReal(s_p), (uint64_t)Rf_asInteger(s_seed), REAL(s_avg), loc_rm);
    free(db); free(id);
    if (st != NTHWISE_OK) { free(loc_rm); UNPROTECT(1); check_status(st); }
    SEXP s_loc = PROTECT(rm_to_r_mat_f64(loc_rm, d, ns));
    free(loc_rm);
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {s_loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_knn_partial_entropy_spectra(SEXP d, SEXP k, SEXP i, SEXP ns, SEXP def, SEXP p, SEXP seed) {
    return knn_spectra_unary(d, k, i, ns, def, p, seed, nthwise_knn_partial_entropy_spectra);
}

SEXP r_knn_partial_tc_spectra(SEXP d, SEXP k, SEXP i, SEXP ns, SEXP def, SEXP p, SEXP seed) {
    return knn_spectra_unary(d, k, i, ns, def, p, seed, nthwise_knn_partial_tc_spectra);
}

SEXP r_knn_partial_kl_spectra(SEXP s_post, SEXP s_prior, SEXP s_k, SEXP s_idxs, SEXP s_ns, SEXP s_def, SEXP s_p, SEXP s_seed) {
    size_t nv1 = 0, npost = 0, nv2 = 0, nprior = 0, ni = 0;
    double *pb = r_mat_to_rm_f64(s_post, &nv1, &npost);
    double *qb = r_mat_to_rm_f64(s_prior, &nv2, &nprior);
    if (nv1 != nv2) { free(pb); free(qb); Rf_error("posterior and prior must have identical nrow"); }
    size_t *id = r_idx0(s_idxs, &ni);
    size_t d = (s_idxs == R_NilValue) ? nv1 : ni;
    bool has_ns = (s_ns != R_NilValue);
    size_t n_mc = has_ns ? (size_t)Rf_asInteger(s_ns) : 0;
    SEXP s_avg = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)d));
    double *loc_rm = (double *)xmalloc(d * npost * sizeof(double));
    nthwise_status_t st = nthwise_knn_partial_kl_spectra(
        pb, nv1, npost, qb, nprior, (size_t)Rf_asInteger(s_k), id, ni, has_ns, n_mc,
        CHAR(STRING_ELT(s_def, 0)), Rf_asReal(s_p), (uint64_t)Rf_asInteger(s_seed), REAL(s_avg), loc_rm);
    free(pb); free(qb); free(id);
    if (st != NTHWISE_OK) { free(loc_rm); UNPROTECT(1); check_status(st); }
    SEXP s_loc = PROTECT(rm_to_r_mat_f64(loc_rm, d, npost));
    free(loc_rm);
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {s_loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_knn_partial_info_spectra(SEXP s_inp, SEXP s_tgt, SEXP s_data, SEXP s_k, SEXP s_ns, SEXP s_def, SEXP s_p, SEXP s_seed) {
    size_t nv = 0, ns = 0, ni = 0, nt = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    size_t *inp = r_idx0(s_inp, &ni);
    size_t *tgt = r_idx0(s_tgt, &nt);
    bool has_ns = (s_ns != R_NilValue);
    size_t n_mc = has_ns ? (size_t)Rf_asInteger(s_ns) : 0;
    SEXP s_avg = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ni));
    double *loc_rm = (double *)xmalloc(ni * ns * sizeof(double));
    nthwise_status_t st = nthwise_knn_partial_info_spectra(
        inp, ni, tgt, nt, db, nv, ns, (size_t)Rf_asInteger(s_k), has_ns, n_mc,
        CHAR(STRING_ELT(s_def, 0)), Rf_asReal(s_p), (uint64_t)Rf_asInteger(s_seed), REAL(s_avg), loc_rm);
    free(db); free(inp); free(tgt);
    if (st != NTHWISE_OK) { free(loc_rm); UNPROTECT(1); check_status(st); }
    SEXP s_loc = PROTECT(rm_to_r_mat_f64(loc_rm, ni, ns));
    free(loc_rm);
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {s_loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

static SEXP knn_rate_unary(
    SEXP s_idxs, SEXP s_data, SEXP s_k, SEXP s_lag, SEXP s_p,
    nthwise_status_t (*fn)(const size_t *, size_t, const double *, size_t, size_t, size_t, size_t, double, double *, double *)
) {
    size_t nv = 0, ns = 0, ni = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    size_t *id = r_idx0(s_idxs, &ni);
    size_t lag = (size_t)Rf_asInteger(s_lag);
    size_t n_eff = ns > lag ? ns - lag : 0;
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)n_eff));
    nthwise_status_t st = fn(id, ni, db, nv, ns, (size_t)Rf_asInteger(s_k), lag, Rf_asReal(s_p), &avg, REAL(loc));
    free(db); free(id);
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_knn_diff_ent_rate(SEXP i, SEXP d, SEXP k, SEXP l, SEXP p) { return knn_rate_unary(i, d, k, l, p, nthwise_knn_differential_entropy_rate); }
SEXP r_knn_tc_rate(SEXP i, SEXP d, SEXP k, SEXP l, SEXP p) { return knn_rate_unary(i, d, k, l, p, nthwise_knn_total_correlation_rate); }
SEXP r_knn_dtc_rate(SEXP i, SEXP d, SEXP k, SEXP l, SEXP p) { return knn_rate_unary(i, d, k, l, p, nthwise_knn_dual_total_correlation_rate); }
SEXP r_knn_sinfo_rate(SEXP i, SEXP d, SEXP k, SEXP l, SEXP p) { return knn_rate_unary(i, d, k, l, p, nthwise_knn_s_information_rate); }
SEXP r_knn_oinfo_rate(SEXP i, SEXP d, SEXP k, SEXP l, SEXP p) { return knn_rate_unary(i, d, k, l, p, nthwise_knn_o_information_rate); }

SEXP r_knn_mi_rate(SEXP s_x, SEXP s_y, SEXP s_data, SEXP s_k, SEXP s_lag, SEXP s_p) {
    size_t nv = 0, ns = 0, nx = 0, ny = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    size_t *ix = r_idx0(s_x, &nx);
    size_t *iy = r_idx0(s_y, &ny);
    size_t lag = (size_t)Rf_asInteger(s_lag);
    size_t n_eff = ns > lag ? ns - lag : 0;
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)n_eff));
    nthwise_status_t st = nthwise_knn_mutual_information_rate(
        ix, nx, iy, ny, db, nv, ns, (size_t)Rf_asInteger(s_k), lag, Rf_asReal(s_p), &avg, REAL(loc));
    free(db); free(ix); free(iy);
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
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

SEXP r_neural_cond_ent(SEXP s_x, SEXP s_y, SEXP s_data, SEXP s_cfg) {
    size_t ns = 0, nv = 0, nx = 0, ny = 0;
    double *db = r_mat_to_rm_f64(s_data, &ns, &nv);
    size_t *ix = r_idx0(s_x, &nx);
    size_t *iy = r_idx0(s_y, &ny);
    nthwise_flow_config_t fc;
    nthwise_train_config_t tc;
    parse_neural_cfgs_vec(s_cfg, &fc, &tc);
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns));
    nthwise_flow_t *flow = NULL;
    nthwise_status_t st = nthwise_neural_conditional_entropy(ix, nx, iy, ny, db, ns, nv, NULL, 0, &fc, &tc, &avg, REAL(loc), &flow);
    free(db); free(ix); free(iy);
    if (flow) nthwise_flow_free(flow);
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_neural_cmi(SEXP s_x, SEXP s_y, SEXP s_z, SEXP s_data, SEXP s_cfg) {
    size_t ns = 0, nv = 0, nx = 0, ny = 0, nz = 0;
    double *db = r_mat_to_rm_f64(s_data, &ns, &nv);
    size_t *ix = r_idx0(s_x, &nx);
    size_t *iy = r_idx0(s_y, &ny);
    size_t *iz = r_idx0(s_z, &nz);
    nthwise_flow_config_t fc;
    nthwise_train_config_t tc;
    parse_neural_cfgs_vec(s_cfg, &fc, &tc);
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns));
    nthwise_status_t st = nthwise_neural_conditional_mutual_information(ix, nx, iy, ny, iz, nz, db, ns, nv, NULL, 0, &fc, &tc, &avg, REAL(loc));
    free(db); free(ix); free(iy); free(iz);
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_neural_kl(SEXP s_fp, SEXP s_fq, SEXP s_ns, SEXP s_seed) {
    nthwise_flow_t *fp = get_flow_ptr(s_fp);
    nthwise_flow_t *fq = get_flow_ptr(s_fq);
    size_t ns = (size_t)Rf_asInteger(s_ns);
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns));
    nthwise_status_t st = nthwise_neural_kl_divergence(fp, fq, ns, (uint64_t)Rf_asInteger(s_seed), &avg, REAL(loc));
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

static SEXP neural_multi_cfg(
    SEXP s_idxs, SEXP s_data, SEXP s_cfg,
    nthwise_status_t (*fn)(const size_t *, size_t, const double *, size_t, size_t, const double *, size_t, const nthwise_flow_config_t *, const nthwise_train_config_t *, double *, double *)
) {
    size_t ns = 0, nv = 0, ni = 0;
    double *db = r_mat_to_rm_f64(s_data, &ns, &nv);
    size_t *id = r_idx0(s_idxs, &ni);
    nthwise_flow_config_t fc;
    nthwise_train_config_t tc;
    parse_neural_cfgs_vec(s_cfg, &fc, &tc);
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns));
    nthwise_status_t st = fn(id, ni, db, ns, nv, NULL, 0, &fc, &tc, &avg, REAL(loc));
    free(db); free(id);
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_neural_dtc(SEXP i, SEXP d, SEXP c) { return neural_multi_cfg(i, d, c, nthwise_neural_dual_total_correlation); }
SEXP r_neural_sinfo(SEXP i, SEXP d, SEXP c) { return neural_multi_cfg(i, d, c, nthwise_neural_s_information); }
SEXP r_neural_desc(SEXP i, SEXP d, SEXP c) { return neural_multi_cfg(i, d, c, nthwise_neural_description_complexity); }
SEXP r_neural_coinfo(SEXP i, SEXP d, SEXP c) { return neural_multi_cfg(i, d, c, nthwise_neural_co_information); }

SEXP r_neural_higher_order(SEXP s_idxs, SEXP s_data, SEXP s_cfg) {
    size_t ns = 0, nv = 0, ni = 0;
    double *db = r_mat_to_rm_f64(s_data, &ns, &nv);
    size_t *id = r_idx0(s_idxs, &ni);
    nthwise_flow_config_t fc;
    nthwise_train_config_t tc;
    parse_neural_cfgs_vec(s_cfg, &fc, &tc);
    nthwise_higher_order_result_t *res = NULL;
    nthwise_status_t st = nthwise_neural_higher_order_information(id, ni, db, ns, nv, NULL, 0, &fc, &tc, &res);
    free(db); free(id);
    check_status(st);
    size_t n = nthwise_higher_order_n_samples(res);
    double tc_a = 0.0, dtc_a = 0.0, si_a = 0.0, oi_a = 0.0;
    st = nthwise_higher_order_get_avgs(res, &tc_a, &dtc_a, &si_a, &oi_a);
    if (st != NTHWISE_OK) { nthwise_higher_order_free(res); check_status(st); }
    SEXP tc_p = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)n));
    SEXP dtc_p = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)n));
    SEXP si_p = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)n));
    SEXP oi_p = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)n));
    st = nthwise_higher_order_copy_ptw(res, REAL(tc_p), REAL(dtc_p), REAL(si_p), REAL(oi_p));
    nthwise_higher_order_free(res);
    if (st != NTHWISE_OK) { UNPROTECT(4); check_status(st); }
    SEXP s_tc_a = PROTECT(Rf_ScalarReal(tc_a));
    SEXP s_dtc_a = PROTECT(Rf_ScalarReal(dtc_a));
    SEXP s_si_a = PROTECT(Rf_ScalarReal(si_a));
    SEXP s_oi_a = PROTECT(Rf_ScalarReal(oi_a));
    const char *pair_names[2] = {"local", "avg"};
    SEXP p1[2] = {tc_p, s_tc_a};
    SEXP p2[2] = {dtc_p, s_dtc_a};
    SEXP p3[2] = {si_p, s_si_a};
    SEXP p4[2] = {oi_p, s_oi_a};
    SEXP l_tc = PROTECT(make_named_list(2, pair_names, p1));
    SEXP l_dtc = PROTECT(make_named_list(2, pair_names, p2));
    SEXP l_si = PROTECT(make_named_list(2, pair_names, p3));
    SEXP l_oi = PROTECT(make_named_list(2, pair_names, p4));
    const char *names[4] = {"tc", "dtc", "sinfo", "oinfo"};
    SEXP vals[4] = {l_tc, l_dtc, l_si, l_oi};
    SEXP out = make_named_list(4, names, vals);
    UNPROTECT(12);
    return out;
}

SEXP r_neural_tse(SEXP s_idxs, SEXP s_data, SEXP s_ns, SEXP s_cfg, SEXP s_seed) {
    size_t ns = 0, nv = 0, ni = 0;
    double *db = r_mat_to_rm_f64(s_data, &ns, &nv);
    size_t *id = r_idx0(s_idxs, &ni);
    nthwise_flow_config_t fc;
    nthwise_train_config_t tc;
    parse_neural_cfgs_vec(s_cfg, &fc, &tc);
    double val = 0.0;
    nthwise_status_t st = nthwise_neural_tse_complexity(
        id, ni, (size_t)Rf_asInteger(s_ns), db, ns, nv, NULL, 0, &fc, &tc, (uint64_t)Rf_asInteger(s_seed), &val);
    free(db); free(id);
    check_status(st);
    return Rf_ScalarReal(val);
}

SEXP r_neural_connected_info(SEXP s_idxs, SEXP s_data, SEXP s_mo, SEXP s_nflow, SEXP s_bins, SEXP s_cfg, SEXP s_seed) {
    size_t ns = 0, nv = 0, ni = 0;
    double *db = r_mat_to_rm_f64(s_data, &ns, &nv);
    size_t *id = r_idx0(s_idxs, &ni);
    bool has_mo = (s_mo != R_NilValue);
    size_t mo = has_mo ? (size_t)Rf_asInteger(s_mo) : ni;
    bool has_b = (s_bins != R_NilValue);
    size_t nb = has_b ? (size_t)Rf_asInteger(s_bins) : 0;
    nthwise_flow_config_t fc;
    nthwise_train_config_t tc;
    parse_neural_cfgs_vec(s_cfg, &fc, &tc);
    size_t cap = mo > 1 ? mo - 1 : 0;
    double *buf = (double *)xmalloc(cap * sizeof(double));
    size_t out_len = 0;
    nthwise_status_t st = nthwise_neural_connected_information(
        id, ni, db, ns, nv, NULL, 0, has_mo, mo, &fc, &tc, (size_t)Rf_asInteger(s_nflow),
        has_b, nb, (uint64_t)Rf_asInteger(s_seed), cap ? buf : NULL, &out_len);
    free(db); free(id);
    if (st != NTHWISE_OK) { free(buf); check_status(st); }
    SEXP out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)out_len));
    memcpy(REAL(out), buf, out_len * sizeof(double));
    free(buf);
    UNPROTECT(1);
    return out;
}

SEXP r_neural_ped(SEXP s_data, SEXP s_inp, SEXP s_cfg) {
    size_t ns = 0, nv = 0, ni = 0;
    double *db = r_mat_to_rm_f64(s_data, &ns, &nv);
    size_t *inp = r_idx0(s_inp, &ni);
    nthwise_flow_config_t fc;
    nthwise_train_config_t tc;
    parse_neural_cfgs_vec(s_cfg, &fc, &tc);
    nthwise_decomp_result_t *res = NULL;
    nthwise_status_t st = nthwise_neural_ped(db, ns, nv, inp, ni, NULL, 0, &fc, &tc, &res);
    free(db); free(inp);
    check_status(st);
    return extract_decomp_and_free(res);
}

SEXP r_neural_phiid(SEXP s_inp, SEXP s_tgt, SEXP s_data, SEXP s_rf, SEXP s_cfg) {
    size_t ns = 0, nv = 0, ni = 0, nt = 0;
    double *db = r_mat_to_rm_f64(s_data, &ns, &nv);
    size_t *inp = r_idx0(s_inp, &ni);
    size_t *tgt = r_idx0(s_tgt, &nt);
    nthwise_flow_config_t fc;
    nthwise_train_config_t tc;
    parse_neural_cfgs_vec(s_cfg, &fc, &tc);
    nthwise_decomp_result_t *res = NULL;
    nthwise_status_t st = nthwise_neural_phiid(inp, ni, tgt, nt, db, ns, nv, NULL, 0, CHAR(STRING_ELT(s_rf, 0)), &fc, &tc, &res);
    free(db); free(inp); free(tgt);
    check_status(st);
    return extract_decomp_and_free(res);
}

SEXP r_neural_gid(SEXP s_inp, SEXP s_post, SEXP s_prior, SEXP s_cfg) {
    size_t np = 0, nv1 = 0, nq = 0, nv2 = 0, ni = 0;
    double *pb = r_mat_to_rm_f64(s_post, &np, &nv1);
    double *qb = r_mat_to_rm_f64(s_prior, &nq, &nv2);
    if (nv1 != nv2) { free(pb); free(qb); Rf_error("posterior and prior must have identical ncol"); }
    size_t *inp = r_idx0(s_inp, &ni);
    nthwise_flow_config_t fc;
    nthwise_train_config_t tc;
    parse_neural_cfgs_vec(s_cfg, &fc, &tc);
    nthwise_decomp_result_t *res = NULL;
    nthwise_status_t st = nthwise_neural_gid(inp, ni, pb, np, nv1, qb, nq, NULL, 0, &fc, &tc, &res);
    free(pb); free(qb); free(inp);
    check_status(st);
    return extract_decomp_and_free(res);
}

SEXP r_neural_idep_pid(SEXP s_i0, SEXP s_i1, SEXP s_tgt, SEXP s_data, SEXP s_bins, SEXP s_cfg, SEXP s_seed) {
    size_t ns = 0, nv = 0, n0 = 0, n1 = 0, nt = 0;
    double *db = r_mat_to_rm_f64(s_data, &ns, &nv);
    size_t *i0 = r_idx0(s_i0, &n0);
    size_t *i1 = r_idx0(s_i1, &n1);
    size_t *tgt = r_idx0(s_tgt, &nt);
    bool has_b = (s_bins != R_NilValue);
    size_t nb = has_b ? (size_t)Rf_asInteger(s_bins) : 0;
    nthwise_flow_config_t fc;
    nthwise_train_config_t tc;
    parse_neural_cfgs_vec(s_cfg, &fc, &tc);
    nthwise_idep_result_t res;
    nthwise_status_t st = nthwise_neural_idep_pid(
        i0, n0, i1, n1, tgt, nt, db, ns, nv, NULL, 0, &fc, &tc, has_b, nb, (uint64_t)Rf_asInteger(s_seed), &res);
    free(db); free(i0); free(i1); free(tgt);
    check_status(st);
    return idep_to_r(res);
}

SEXP r_neural_alpha_synergistic_entropy(SEXP s_idxs, SEXP s_data, SEXP s_alpha, SEXP s_ns, SEXP s_def, SEXP s_cfg, SEXP s_seed) {
    size_t ns = 0, nv = 0, ni = 0;
    double *db = r_mat_to_rm_f64(s_data, &ns, &nv);
    size_t *id = r_idx0(s_idxs, &ni);
    bool has_ns = (s_ns != R_NilValue);
    size_t n_mc = has_ns ? (size_t)Rf_asInteger(s_ns) : 0;
    nthwise_flow_config_t fc;
    nthwise_train_config_t tc;
    parse_neural_cfgs_vec(s_cfg, &fc, &tc);
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns));
    nthwise_status_t st = nthwise_neural_alpha_synergistic_entropy(
        id, ni, db, ns, nv, NULL, 0, (size_t)Rf_asInteger(s_alpha), has_ns, n_mc,
        CHAR(STRING_ELT(s_def, 0)), &fc, &tc, (uint64_t)Rf_asInteger(s_seed), &avg, REAL(loc));
    free(db); free(id);
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

static SEXP neural_spectra_unary(
    SEXP s_idxs, SEXP s_data, SEXP s_ns, SEXP s_def, SEXP s_cfg, SEXP s_seed,
    nthwise_status_t (*fn)(const size_t *, size_t, const double *, size_t, size_t, const double *, size_t, bool, size_t, const char *, const nthwise_flow_config_t *, const nthwise_train_config_t *, uint64_t, double *, double *)
) {
    size_t ns = 0, nv = 0, ni = 0;
    double *db = r_mat_to_rm_f64(s_data, &ns, &nv);
    size_t *id = r_idx0(s_idxs, &ni);
    bool has_ns = (s_ns != R_NilValue);
    size_t n_mc = has_ns ? (size_t)Rf_asInteger(s_ns) : 0;
    nthwise_flow_config_t fc;
    nthwise_train_config_t tc;
    parse_neural_cfgs_vec(s_cfg, &fc, &tc);
    SEXP s_avg = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ni));
    double *loc_rm = (double *)xmalloc(ni * ns * sizeof(double));
    nthwise_status_t st = fn(id, ni, db, ns, nv, NULL, 0, has_ns, n_mc, CHAR(STRING_ELT(s_def, 0)), &fc, &tc, (uint64_t)Rf_asInteger(s_seed), REAL(s_avg), loc_rm);
    free(db); free(id);
    if (st != NTHWISE_OK) { free(loc_rm); UNPROTECT(1); check_status(st); }
    SEXP s_loc = PROTECT(rm_to_r_mat_f64(loc_rm, ni, ns));
    free(loc_rm);
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {s_loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_neural_partial_entropy_spectra(SEXP i, SEXP d, SEXP ns, SEXP def, SEXP cfg, SEXP seed) {
    return neural_spectra_unary(i, d, ns, def, cfg, seed, nthwise_neural_partial_entropy_spectra);
}

SEXP r_neural_partial_tc_spectra(SEXP i, SEXP d, SEXP ns, SEXP def, SEXP cfg, SEXP seed) {
    return neural_spectra_unary(i, d, ns, def, cfg, seed, nthwise_neural_partial_tc_spectra);
}

SEXP r_neural_partial_kl_spectra(SEXP s_idxs, SEXP s_post, SEXP s_prior, SEXP s_ns, SEXP s_def, SEXP s_cfg, SEXP s_seed) {
    size_t np = 0, nv1 = 0, nq = 0, nv2 = 0, ni = 0;
    double *pb = r_mat_to_rm_f64(s_post, &np, &nv1);
    double *qb = r_mat_to_rm_f64(s_prior, &nq, &nv2);
    if (nv1 != nv2) { free(pb); free(qb); Rf_error("posterior and prior must have identical ncol"); }
    size_t *id = r_idx0(s_idxs, &ni);
    bool has_ns = (s_ns != R_NilValue);
    size_t n_mc = has_ns ? (size_t)Rf_asInteger(s_ns) : 0;
    nthwise_flow_config_t fc;
    nthwise_train_config_t tc;
    parse_neural_cfgs_vec(s_cfg, &fc, &tc);
    SEXP s_avg = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ni));
    double *loc_rm = (double *)xmalloc(ni * np * sizeof(double));
    nthwise_status_t st = nthwise_neural_partial_kl_spectra(
        id, ni, pb, np, nv1, qb, nq, NULL, 0, has_ns, n_mc, CHAR(STRING_ELT(s_def, 0)),
        &fc, &tc, (uint64_t)Rf_asInteger(s_seed), REAL(s_avg), loc_rm);
    free(pb); free(qb); free(id);
    if (st != NTHWISE_OK) { free(loc_rm); UNPROTECT(1); check_status(st); }
    SEXP s_loc = PROTECT(rm_to_r_mat_f64(loc_rm, ni, np));
    free(loc_rm);
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {s_loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_neural_partial_info_spectra(SEXP s_inp, SEXP s_tgt, SEXP s_data, SEXP s_ns, SEXP s_def, SEXP s_cfg, SEXP s_seed) {
    size_t ns = 0, nv = 0, ni = 0, nt = 0;
    double *db = r_mat_to_rm_f64(s_data, &ns, &nv);
    size_t *inp = r_idx0(s_inp, &ni);
    size_t *tgt = r_idx0(s_tgt, &nt);
    bool has_ns = (s_ns != R_NilValue);
    size_t n_mc = has_ns ? (size_t)Rf_asInteger(s_ns) : 0;
    nthwise_flow_config_t fc;
    nthwise_train_config_t tc;
    parse_neural_cfgs_vec(s_cfg, &fc, &tc);
    SEXP s_avg = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ni));
    double *loc_rm = (double *)xmalloc(ni * ns * sizeof(double));
    nthwise_status_t st = nthwise_neural_partial_info_spectra(
        inp, ni, tgt, nt, db, ns, nv, NULL, 0, has_ns, n_mc, CHAR(STRING_ELT(s_def, 0)),
        &fc, &tc, (uint64_t)Rf_asInteger(s_seed), REAL(s_avg), loc_rm);
    free(db); free(inp); free(tgt);
    if (st != NTHWISE_OK) { free(loc_rm); UNPROTECT(1); check_status(st); }
    SEXP s_loc = PROTECT(rm_to_r_mat_f64(loc_rm, ni, ns));
    free(loc_rm);
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {s_loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_neural_diff_ent_rate(SEXP s_idxs, SEXP s_data, SEXP s_lag, SEXP s_cfg) {
    size_t ns = 0, nv = 0, ni = 0;
    double *db = r_mat_to_rm_f64(s_data, &ns, &nv);
    size_t *id = r_idx0(s_idxs, &ni);
    size_t lag = (size_t)Rf_asInteger(s_lag);
    size_t n_eff = ns > lag ? ns - lag : 0;
    nthwise_flow_config_t fc;
    nthwise_train_config_t tc;
    parse_neural_cfgs_vec(s_cfg, &fc, &tc);
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)n_eff));
    nthwise_flow_t *flow = NULL;
    nthwise_status_t st = nthwise_neural_differential_entropy_rate(id, ni, db, ns, nv, lag, NULL, 0, &fc, &tc, &avg, REAL(loc), &flow);
    free(db); free(id);
    if (flow) nthwise_flow_free(flow);
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_neural_mi_rate(SEXP s_x, SEXP s_y, SEXP s_data, SEXP s_lag, SEXP s_cfg) {
    size_t ns = 0, nv = 0, nx = 0, ny = 0;
    double *db = r_mat_to_rm_f64(s_data, &ns, &nv);
    size_t *ix = r_idx0(s_x, &nx);
    size_t *iy = r_idx0(s_y, &ny);
    size_t lag = (size_t)Rf_asInteger(s_lag);
    size_t n_eff = ns > lag ? ns - lag : 0;
    nthwise_flow_config_t fc;
    nthwise_train_config_t tc;
    parse_neural_cfgs_vec(s_cfg, &fc, &tc);
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)n_eff));
    nthwise_status_t st = nthwise_neural_mutual_information_rate(ix, nx, iy, ny, db, ns, nv, lag, NULL, 0, &fc, &tc, &avg, REAL(loc));
    free(db); free(ix); free(iy);
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

static SEXP neural_rate_unary(
    SEXP s_idxs, SEXP s_data, SEXP s_lag, SEXP s_cfg,
    nthwise_status_t (*fn)(const size_t *, size_t, const double *, size_t, size_t, size_t, const double *, size_t, const nthwise_flow_config_t *, const nthwise_train_config_t *, double *, double *)
) {
    size_t ns = 0, nv = 0, ni = 0;
    double *db = r_mat_to_rm_f64(s_data, &ns, &nv);
    size_t *id = r_idx0(s_idxs, &ni);
    size_t lag = (size_t)Rf_asInteger(s_lag);
    size_t n_eff = ns > lag ? ns - lag : 0;
    nthwise_flow_config_t fc;
    nthwise_train_config_t tc;
    parse_neural_cfgs_vec(s_cfg, &fc, &tc);
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)n_eff));
    nthwise_status_t st = fn(id, ni, db, ns, nv, lag, NULL, 0, &fc, &tc, &avg, REAL(loc));
    free(db); free(id);
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_neural_tc_rate(SEXP i, SEXP d, SEXP l, SEXP c) { return neural_rate_unary(i, d, l, c, nthwise_neural_total_correlation_rate); }
SEXP r_neural_dtc_rate(SEXP i, SEXP d, SEXP l, SEXP c) { return neural_rate_unary(i, d, l, c, nthwise_neural_dual_total_correlation_rate); }
SEXP r_neural_sinfo_rate(SEXP i, SEXP d, SEXP l, SEXP c) { return neural_rate_unary(i, d, l, c, nthwise_neural_s_information_rate); }
SEXP r_neural_oinfo_rate(SEXP i, SEXP d, SEXP l, SEXP c) { return neural_rate_unary(i, d, l, c, nthwise_neural_o_information_rate); }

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
SEXP r_mixed_desc(SEXP d, SEXP c, SEXP i, SEXP e, SEXP k) { return mixed_multi_fn(d, c, i, e, k, nthwise_mixed_description_complexity); }
SEXP r_mixed_coinfo(SEXP d, SEXP c, SEXP i, SEXP e, SEXP k) { return mixed_multi_fn(d, c, i, e, k, nthwise_mixed_co_information); }

SEXP r_mixed_kl(SEXP s_dp, SEXP s_cp, SEXP s_dq, SEXP s_cq, SEXP s_est, SEXP s_k) {
    size_t nd1 = 0, npost1 = 0, nc1 = 0, npost2 = 0, nd2 = 0, nprior1 = 0, nc2 = 0, nprior2 = 0;
    int64_t *dp = r_mat_to_rm_i64(s_dp, &nd1, &npost1);
    double *cp = r_mat_to_rm_f64(s_cp, &nc1, &npost2);
    int64_t *dq = r_mat_to_rm_i64(s_dq, &nd2, &nprior1);
    double *cq = r_mat_to_rm_f64(s_cq, &nc2, &nprior2);
    if (npost1 != npost2 || nprior1 != nprior2 || nd1 != nd2 || nc1 != nc2) {
        free(dp); free(cp); free(dq); free(cq);
        Rf_error("nthwise: mismatched mixed posterior/prior shapes");
    }
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)npost1));
    nthwise_status_t st = nthwise_mixed_kl_divergence(
        dp, nd1, cp, nc1, npost1, dq, cq, nprior1, CHAR(STRING_ELT(s_est, 0)), (size_t)Rf_asInteger(s_k), &avg, REAL(loc));
    free(dp); free(cp); free(dq); free(cq);
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_mixed_tse(SEXP s_d, SEXP s_c, SEXP s_ns, SEXP s_idxs, SEXP s_est, SEXP s_k, SEXP s_seed) {
    size_t nd = 0, ns1 = 0, nc = 0, ns2 = 0, ni = 0;
    int64_t *dv = r_mat_to_rm_i64(s_d, &nd, &ns1);
    double *cv = r_mat_to_rm_f64(s_c, &nc, &ns2);
    size_t *id = r_idx0(s_idxs, &ni);
    double val = 0.0;
    nthwise_status_t st = nthwise_mixed_tse_complexity(
        dv, nd, cv, nc, ns1, (size_t)Rf_asInteger(s_ns), id, ni,
        CHAR(STRING_ELT(s_est, 0)), (size_t)Rf_asInteger(s_k), (uint64_t)Rf_asInteger(s_seed), &val);
    free(dv); free(cv); free(id);
    check_status(st);
    return Rf_ScalarReal(val);
}

SEXP r_mixed_connected_info(SEXP s_d, SEXP s_c, SEXP s_idxs, SEXP s_mo, SEXP s_est, SEXP s_k, SEXP s_bins) {
    size_t nd = 0, ns1 = 0, nc = 0, ns2 = 0, ni = 0;
    int64_t *dv = r_mat_to_rm_i64(s_d, &nd, &ns1);
    double *cv = r_mat_to_rm_f64(s_c, &nc, &ns2);
    size_t *id = r_idx0(s_idxs, &ni);
    size_t d = (s_idxs == R_NilValue) ? (nd + nc) : ni;
    bool has_mo = (s_mo != R_NilValue);
    size_t mo = has_mo ? (size_t)Rf_asInteger(s_mo) : d;
    bool has_b = (s_bins != R_NilValue);
    size_t nb = has_b ? (size_t)Rf_asInteger(s_bins) : 0;
    size_t cap = mo > 1 ? mo - 1 : 0;
    double *buf = (double *)xmalloc(cap * sizeof(double));
    size_t out_len = 0;
    nthwise_status_t st = nthwise_mixed_connected_information(
        dv, nd, cv, nc, ns1, id, ni, has_mo, mo, CHAR(STRING_ELT(s_est, 0)),
        (size_t)Rf_asInteger(s_k), has_b, nb, cap ? buf : NULL, &out_len);
    free(dv); free(cv); free(id);
    if (st != NTHWISE_OK) { free(buf); check_status(st); }
    SEXP out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)out_len));
    memcpy(REAL(out), buf, out_len * sizeof(double));
    free(buf);
    UNPROTECT(1);
    return out;
}

SEXP r_mixed_ped(SEXP s_d, SEXP s_c, SEXP s_inp, SEXP s_est, SEXP s_k) {
    size_t nd = 0, ns1 = 0, nc = 0, ns2 = 0, ni = 0;
    int64_t *dv = r_mat_to_rm_i64(s_d, &nd, &ns1);
    double *cv = r_mat_to_rm_f64(s_c, &nc, &ns2);
    size_t *inp = r_idx0(s_inp, &ni);
    nthwise_decomp_result_t *res = NULL;
    nthwise_status_t st = nthwise_mixed_ped(
        dv, nd, cv, nc, ns1, inp, ni, CHAR(STRING_ELT(s_est, 0)), (size_t)Rf_asInteger(s_k), &res);
    free(dv); free(cv); free(inp);
    check_status(st);
    return extract_decomp_and_free(res);
}

SEXP r_mixed_phiid(SEXP s_inp, SEXP s_tgt, SEXP s_d, SEXP s_c, SEXP s_rf, SEXP s_est, SEXP s_k) {
    size_t nd = 0, ns1 = 0, nc = 0, ns2 = 0, ni = 0, nt = 0;
    int64_t *dv = r_mat_to_rm_i64(s_d, &nd, &ns1);
    double *cv = r_mat_to_rm_f64(s_c, &nc, &ns2);
    size_t *inp = r_idx0(s_inp, &ni);
    size_t *tgt = r_idx0(s_tgt, &nt);
    nthwise_decomp_result_t *res = NULL;
    nthwise_status_t st = nthwise_mixed_phiid(
        inp, ni, tgt, nt, dv, nd, cv, nc, ns1,
        CHAR(STRING_ELT(s_rf, 0)), CHAR(STRING_ELT(s_est, 0)), (size_t)Rf_asInteger(s_k), &res);
    free(dv); free(cv); free(inp); free(tgt);
    check_status(st);
    return extract_decomp_and_free(res);
}

SEXP r_mixed_gid(SEXP s_inp, SEXP s_dp, SEXP s_cp, SEXP s_dq, SEXP s_cq, SEXP s_est, SEXP s_k) {
    size_t nd1 = 0, npost1 = 0, nc1 = 0, npost2 = 0, nd2 = 0, nprior1 = 0, nc2 = 0, nprior2 = 0, ni = 0;
    int64_t *dp = r_mat_to_rm_i64(s_dp, &nd1, &npost1);
    double *cp = r_mat_to_rm_f64(s_cp, &nc1, &npost2);
    int64_t *dq = r_mat_to_rm_i64(s_dq, &nd2, &nprior1);
    double *cq = r_mat_to_rm_f64(s_cq, &nc2, &nprior2);
    size_t *inp = r_idx0(s_inp, &ni);
    nthwise_decomp_result_t *res = NULL;
    nthwise_status_t st = nthwise_mixed_gid(
        inp, ni, dp, nd1, cp, nc1, npost1, dq, cq, nprior1, CHAR(STRING_ELT(s_est, 0)), (size_t)Rf_asInteger(s_k), &res);
    free(dp); free(cp); free(dq); free(cq); free(inp);
    check_status(st);
    return extract_decomp_and_free(res);
}

SEXP r_mixed_alpha_synergistic_entropy(SEXP s_d, SEXP s_c, SEXP s_alpha, SEXP s_idxs, SEXP s_ns, SEXP s_def, SEXP s_est, SEXP s_k, SEXP s_seed) {
    size_t nd = 0, ns1 = 0, nc = 0, ns2 = 0, ni = 0;
    int64_t *dv = r_mat_to_rm_i64(s_d, &nd, &ns1);
    double *cv = r_mat_to_rm_f64(s_c, &nc, &ns2);
    size_t *id = r_idx0(s_idxs, &ni);
    bool has_ns = (s_ns != R_NilValue);
    size_t n_mc = has_ns ? (size_t)Rf_asInteger(s_ns) : 0;
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ns1));
    nthwise_status_t st = nthwise_mixed_alpha_synergistic_entropy(
        dv, nd, cv, nc, ns1, id, ni, (size_t)Rf_asInteger(s_alpha), has_ns, n_mc,
        CHAR(STRING_ELT(s_def, 0)), CHAR(STRING_ELT(s_est, 0)), (size_t)Rf_asInteger(s_k),
        (uint64_t)Rf_asInteger(s_seed), &avg, REAL(loc));
    free(dv); free(cv); free(id);
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

static SEXP mixed_spectra_unary(
    SEXP s_d, SEXP s_c, SEXP s_idxs, SEXP s_ns, SEXP s_def, SEXP s_est, SEXP s_k, SEXP s_seed,
    nthwise_status_t (*fn)(const int64_t *, size_t, const double *, size_t, size_t, const size_t *, size_t, bool, size_t, const char *, const char *, size_t, uint64_t, double *, double *)
) {
    size_t nd = 0, ns1 = 0, nc = 0, ns2 = 0, ni = 0;
    int64_t *dv = r_mat_to_rm_i64(s_d, &nd, &ns1);
    double *cv = r_mat_to_rm_f64(s_c, &nc, &ns2);
    size_t *id = r_idx0(s_idxs, &ni);
    size_t d = (s_idxs == R_NilValue) ? (nd + nc) : ni;
    bool has_ns = (s_ns != R_NilValue);
    size_t n_mc = has_ns ? (size_t)Rf_asInteger(s_ns) : 0;
    SEXP s_avg = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)d));
    double *loc_rm = (double *)xmalloc(d * ns1 * sizeof(double));
    nthwise_status_t st = fn(dv, nd, cv, nc, ns1, id, ni, has_ns, n_mc, CHAR(STRING_ELT(s_def, 0)), CHAR(STRING_ELT(s_est, 0)), (size_t)Rf_asInteger(s_k), (uint64_t)Rf_asInteger(s_seed), REAL(s_avg), loc_rm);
    free(dv); free(cv); free(id);
    if (st != NTHWISE_OK) { free(loc_rm); UNPROTECT(1); check_status(st); }
    SEXP s_loc = PROTECT(rm_to_r_mat_f64(loc_rm, d, ns1));
    free(loc_rm);
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {s_loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_mixed_partial_entropy_spectra(SEXP d, SEXP c, SEXP i, SEXP ns, SEXP def, SEXP est, SEXP k, SEXP seed) {
    return mixed_spectra_unary(d, c, i, ns, def, est, k, seed, nthwise_mixed_partial_entropy_spectra);
}

SEXP r_mixed_partial_tc_spectra(SEXP d, SEXP c, SEXP i, SEXP ns, SEXP def, SEXP est, SEXP k, SEXP seed) {
    return mixed_spectra_unary(d, c, i, ns, def, est, k, seed, nthwise_mixed_partial_tc_spectra);
}

SEXP r_mixed_partial_kl_spectra(SEXP s_dp, SEXP s_cp, SEXP s_dq, SEXP s_cq, SEXP s_idxs, SEXP s_ns, SEXP s_def, SEXP s_est, SEXP s_k, SEXP s_seed) {
    size_t nd1 = 0, npost1 = 0, nc1 = 0, npost2 = 0, nd2 = 0, nprior1 = 0, nc2 = 0, nprior2 = 0, ni = 0;
    int64_t *dp = r_mat_to_rm_i64(s_dp, &nd1, &npost1);
    double *cp = r_mat_to_rm_f64(s_cp, &nc1, &npost2);
    int64_t *dq = r_mat_to_rm_i64(s_dq, &nd2, &nprior1);
    double *cq = r_mat_to_rm_f64(s_cq, &nc2, &nprior2);
    size_t *id = r_idx0(s_idxs, &ni);
    size_t d = (s_idxs == R_NilValue) ? (nd1 + nc1) : ni;
    bool has_ns = (s_ns != R_NilValue);
    size_t n_mc = has_ns ? (size_t)Rf_asInteger(s_ns) : 0;
    SEXP s_avg = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)d));
    double *loc_rm = (double *)xmalloc(d * npost1 * sizeof(double));
    nthwise_status_t st = nthwise_mixed_partial_kl_spectra(
        dp, nd1, cp, nc1, npost1, dq, cq, nprior1, id, ni, has_ns, n_mc,
        CHAR(STRING_ELT(s_def, 0)), CHAR(STRING_ELT(s_est, 0)), (size_t)Rf_asInteger(s_k),
        (uint64_t)Rf_asInteger(s_seed), REAL(s_avg), loc_rm);
    free(dp); free(cp); free(dq); free(cq); free(id);
    if (st != NTHWISE_OK) { free(loc_rm); UNPROTECT(1); check_status(st); }
    SEXP s_loc = PROTECT(rm_to_r_mat_f64(loc_rm, d, npost1));
    free(loc_rm);
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {s_loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_mixed_partial_info_spectra(SEXP s_inp, SEXP s_tgt, SEXP s_d, SEXP s_c, SEXP s_ns, SEXP s_def, SEXP s_est, SEXP s_k, SEXP s_seed) {
    size_t nd = 0, ns1 = 0, nc = 0, ns2 = 0, ni = 0, nt = 0;
    int64_t *dv = r_mat_to_rm_i64(s_d, &nd, &ns1);
    double *cv = r_mat_to_rm_f64(s_c, &nc, &ns2);
    size_t *inp = r_idx0(s_inp, &ni);
    size_t *tgt = r_idx0(s_tgt, &nt);
    bool has_ns = (s_ns != R_NilValue);
    size_t n_mc = has_ns ? (size_t)Rf_asInteger(s_ns) : 0;
    SEXP s_avg = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)ni));
    double *loc_rm = (double *)xmalloc(ni * ns1 * sizeof(double));
    nthwise_status_t st = nthwise_mixed_partial_info_spectra(
        inp, ni, tgt, nt, dv, nd, cv, nc, ns1, has_ns, n_mc,
        CHAR(STRING_ELT(s_def, 0)), CHAR(STRING_ELT(s_est, 0)), (size_t)Rf_asInteger(s_k),
        (uint64_t)Rf_asInteger(s_seed), REAL(s_avg), loc_rm);
    free(dv); free(cv); free(inp); free(tgt);
    if (st != NTHWISE_OK) { free(loc_rm); UNPROTECT(1); check_status(st); }
    SEXP s_loc = PROTECT(rm_to_r_mat_f64(loc_rm, ni, ns1));
    free(loc_rm);
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {s_loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

static SEXP mixed_rate_unary(
    SEXP s_d, SEXP s_c, SEXP s_idxs, SEXP s_lag, SEXP s_est, SEXP s_k,
    nthwise_status_t (*fn)(const size_t *, size_t, const int64_t *, size_t, const double *, size_t, size_t, size_t, const char *, size_t, double *, double *)
) {
    size_t nd = 0, ns1 = 0, nc = 0, ns2 = 0, ni = 0;
    int64_t *dv = r_mat_to_rm_i64(s_d, &nd, &ns1);
    double *cv = r_mat_to_rm_f64(s_c, &nc, &ns2);
    size_t *id = r_idx0(s_idxs, &ni);
    size_t lag = (size_t)Rf_asInteger(s_lag);
    size_t n_eff = ns1 > lag ? ns1 - lag : 0;
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)n_eff));
    nthwise_status_t st = fn(id, ni, dv, nd, cv, nc, ns1, lag, CHAR(STRING_ELT(s_est, 0)), (size_t)Rf_asInteger(s_k), &avg, REAL(loc));
    free(dv); free(cv); free(id);
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_mixed_shannon_ent_rate(SEXP d, SEXP c, SEXP i, SEXP l, SEXP e, SEXP k) { return mixed_rate_unary(d, c, i, l, e, k, nthwise_mixed_shannon_entropy_rate); }
SEXP r_mixed_tc_rate(SEXP d, SEXP c, SEXP i, SEXP l, SEXP e, SEXP k) { return mixed_rate_unary(d, c, i, l, e, k, nthwise_mixed_total_correlation_rate); }
SEXP r_mixed_dtc_rate(SEXP d, SEXP c, SEXP i, SEXP l, SEXP e, SEXP k) { return mixed_rate_unary(d, c, i, l, e, k, nthwise_mixed_dual_total_correlation_rate); }
SEXP r_mixed_sinfo_rate(SEXP d, SEXP c, SEXP i, SEXP l, SEXP e, SEXP k) { return mixed_rate_unary(d, c, i, l, e, k, nthwise_mixed_s_information_rate); }
SEXP r_mixed_oinfo_rate(SEXP d, SEXP c, SEXP i, SEXP l, SEXP e, SEXP k) { return mixed_rate_unary(d, c, i, l, e, k, nthwise_mixed_o_information_rate); }

SEXP r_mixed_mi_rate(SEXP s_x, SEXP s_y, SEXP s_d, SEXP s_c, SEXP s_lag, SEXP s_est, SEXP s_k) {
    size_t nd = 0, ns1 = 0, nc = 0, ns2 = 0, nx = 0, ny = 0;
    int64_t *dv = r_mat_to_rm_i64(s_d, &nd, &ns1);
    double *cv = r_mat_to_rm_f64(s_c, &nc, &ns2);
    size_t *ix = r_idx0(s_x, &nx);
    size_t *iy = r_idx0(s_y, &ny);
    size_t lag = (size_t)Rf_asInteger(s_lag);
    size_t n_eff = ns1 > lag ? ns1 - lag : 0;
    double avg = 0.0;
    SEXP loc = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)n_eff));
    nthwise_status_t st = nthwise_mixed_mutual_information_rate(
        ix, nx, iy, ny, dv, nd, cv, nc, ns1, lag, CHAR(STRING_ELT(s_est, 0)), (size_t)Rf_asInteger(s_k), &avg, REAL(loc));
    free(dv); free(cv); free(ix); free(iy);
    if (st != NTHWISE_OK) { UNPROTECT(1); check_status(st); }
    SEXP s_avg = PROTECT(Rf_ScalarReal(avg));
    const char *names[2] = {"local", "avg"};
    SEXP vals[2] = {loc, s_avg};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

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
    if (Rf_isMatrix(s_imp) && Rf_isMatrix(s_asym)) {
        size_t np1 = 0, nn1 = 0, np2 = 0, nn2 = 0;
        double *im = r_mat_to_rm_f64(s_imp, &np1, &nn1);
        double *am = r_mat_to_rm_f64(s_asym, &np2, &nn2);
        if (np1 != np2 || nn1 != nn2) { free(im); free(am); Rf_error("impact and asymptotic shapes must match"); }
        SEXP out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)nn1));
        nthwise_status_t st = nthwise_impact_node_roles_partitioned(im, am, np1, nn1, REAL(out));
        free(im); free(am);
        UNPROTECT(1);
        check_status(st);
        return out;
    }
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

SEXP r_impact_exact_markov_partitioned(SEXP s_tm, SEXP s_st, SEXP s_part, SEXP s_init, SEXP s_lags, SEXP s_mode, SEXP s_model, SEXP s_horizon) {
    size_t ns = 0, ns2 = 0, sr = 0, nn = 0, nl = 0;
    double *tm = r_mat_to_rm_f64(s_tm, &ns, &ns2);
    int64_t *st_tbl = r_mat_to_rm_i64(s_st, &sr, &nn);
    SEXP sp = PROTECT(Rf_coerceVector(s_part, INTSXP));
    int64_t *part = (int64_t *)xmalloc(ns * sizeof(int64_t));
    for (size_t i = 0; i < ns; ++i) part[i] = (int64_t)INTEGER(sp)[i];
    SEXP init = (s_init == R_NilValue) ? R_NilValue : PROTECT(Rf_coerceVector(s_init, REALSXP));
    size_t *lg = r_usize_vec(s_lags, &nl);
    nthwise_partitioned_impact_result_t *res = NULL;
    nthwise_status_t st = nthwise_impact_exact_markov_partitioned(
        tm, ns, st_tbl, nn, part, init == R_NilValue ? NULL : REAL(init), lg, nl,
        CHAR(STRING_ELT(s_mode, 0)), CHAR(STRING_ELT(s_model, 0)), CHAR(STRING_ELT(s_horizon, 0)), &res);
    free(tm); free(st_tbl); free(part); free(lg);
    UNPROTECT(s_init != R_NilValue ? 2 : 1);
    check_status(st);
    return extract_partitioned_impact_and_free(res);
}

SEXP r_impact_discrete_partitioned(SEXP s_data, SEXP s_part, SEXP s_lags, SEXP s_tgts, SEXP s_srcs, SEXP s_mode, SEXP s_model, SEXP s_horizon, SEXP s_bias, SEXP s_min_s) {
    size_t nv = 0, ns = 0, nl = 0, nt = 0, nsrc = 0;
    int64_t *db = r_mat_to_rm_i64(s_data, &nv, &ns);
    SEXP sp = PROTECT(Rf_coerceVector(s_part, INTSXP));
    int64_t *part = (int64_t *)xmalloc(ns * sizeof(int64_t));
    for (size_t i = 0; i < ns; ++i) part[i] = (int64_t)INTEGER(sp)[i];
    size_t *lg = r_usize_vec(s_lags, &nl);
    size_t *tgts = r_idx0(s_tgts, &nt);
    size_t *srcs = r_idx0(s_srcs, &nsrc);
    nthwise_partitioned_impact_result_t *res = NULL;
    nthwise_status_t st = nthwise_impact_discrete_partitioned(
        db, nv, ns, part, lg, nl, tgts, nt, srcs, nsrc,
        CHAR(STRING_ELT(s_mode, 0)), CHAR(STRING_ELT(s_model, 0)), CHAR(STRING_ELT(s_horizon, 0)),
        Rf_asLogical(s_bias) != 0, (size_t)Rf_asInteger(s_min_s), &res);
    free(db); free(part); free(lg); free(tgts); free(srcs);
    UNPROTECT(1);
    check_status(st);
    return extract_partitioned_impact_and_free(res);
}

SEXP r_impact_discrete_asymptotic(SEXP s_data, SEXP s_lags, SEXP s_tgts, SEXP s_srcs, SEXP s_mode, SEXP s_model, SEXP s_bias) {
    size_t nv = 0, ns = 0, nl = 0, nt = 0, nsrc = 0;
    int64_t *db = r_mat_to_rm_i64(s_data, &nv, &ns);
    size_t *lg = r_usize_vec(s_lags, &nl);
    size_t *tgts = r_idx0(s_tgts, &nt);
    size_t *srcs = r_idx0(s_srcs, &nsrc);
    size_t n_out = (s_tgts == R_NilValue) ? nv : nt;
    SEXP out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)n_out));
    nthwise_status_t st = nthwise_impact_discrete_asymptotic(
        db, nv, ns, lg, nl, tgts, nt, srcs, nsrc,
        CHAR(STRING_ELT(s_mode, 0)), CHAR(STRING_ELT(s_model, 0)), Rf_asLogical(s_bias) != 0, REAL(out));
    free(db); free(lg); free(tgts); free(srcs);
    UNPROTECT(1);
    check_status(st);
    return out;
}

SEXP r_impact_gaussian_asymptotic(SEXP s_data, SEXP s_lags, SEXP s_tgts, SEXP s_srcs, SEXP s_mode, SEXP s_model) {
    size_t nv = 0, ns = 0, nl = 0, nt = 0, nsrc = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    size_t *lg = r_usize_vec(s_lags, &nl);
    size_t *tgts = r_idx0(s_tgts, &nt);
    size_t *srcs = r_idx0(s_srcs, &nsrc);
    size_t n_out = (s_tgts == R_NilValue) ? nv : nt;
    SEXP out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)n_out));
    nthwise_status_t st = nthwise_impact_gaussian_asymptotic(
        db, nv, ns, lg, nl, tgts, nt, srcs, nsrc,
        CHAR(STRING_ELT(s_mode, 0)), CHAR(STRING_ELT(s_model, 0)), REAL(out));
    free(db); free(lg); free(tgts); free(srcs);
    UNPROTECT(1);
    check_status(st);
    return out;
}

SEXP r_impact_knn_decay(SEXP s_data, SEXP s_lags, SEXP s_k, SEXP s_tgts, SEXP s_srcs, SEXP s_mode, SEXP s_alg, SEXP s_p) {
    size_t nv = 0, ns = 0, nl = 0, nt = 0, nsrc = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    size_t *lg = r_usize_vec(s_lags, &nl);
    size_t *tgts = r_idx0(s_tgts, &nt);
    size_t *srcs = r_idx0(s_srcs, &nsrc);
    size_t n_out = (s_tgts == R_NilValue) ? nv : nt;
    double *out_rm = (double *)xmalloc(n_out * nl * sizeof(double));
    nthwise_status_t st = nthwise_impact_knn_decay(
        db, nv, ns, lg, nl, (size_t)Rf_asInteger(s_k), tgts, nt, srcs, nsrc,
        CHAR(STRING_ELT(s_mode, 0)), (size_t)Rf_asInteger(s_alg), Rf_asReal(s_p), out_rm);
    free(db); free(lg); free(tgts); free(srcs);
    if (st != NTHWISE_OK) { free(out_rm); check_status(st); }
    SEXP out = rm_to_r_mat_f64(out_rm, n_out, nl);
    free(out_rm);
    return out;
}

SEXP r_impact_knn(SEXP s_data, SEXP s_lags, SEXP s_k, SEXP s_tgts, SEXP s_srcs, SEXP s_mode, SEXP s_model, SEXP s_horizon, SEXP s_alg, SEXP s_p) {
    size_t nv = 0, ns = 0, nl = 0, nt = 0, nsrc = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    size_t *lg = r_usize_vec(s_lags, &nl);
    size_t *tgts = r_idx0(s_tgts, &nt);
    size_t *srcs = r_idx0(s_srcs, &nsrc);
    nthwise_impact_result_t *res = NULL;
    nthwise_status_t st = nthwise_impact_knn(
        db, nv, ns, lg, nl, (size_t)Rf_asInteger(s_k), tgts, nt, srcs, nsrc,
        CHAR(STRING_ELT(s_mode, 0)), CHAR(STRING_ELT(s_model, 0)), CHAR(STRING_ELT(s_horizon, 0)),
        (size_t)Rf_asInteger(s_alg), Rf_asReal(s_p), &res);
    free(db); free(lg); free(tgts); free(srcs);
    check_status(st);
    return extract_impact_and_free(res);
}

SEXP r_impact_knn_asymptotic(SEXP s_data, SEXP s_lags, SEXP s_k, SEXP s_tgts, SEXP s_srcs, SEXP s_mode, SEXP s_model, SEXP s_alg, SEXP s_p) {
    size_t nv = 0, ns = 0, nl = 0, nt = 0, nsrc = 0;
    double *db = r_mat_to_rm_f64(s_data, &nv, &ns);
    size_t *lg = r_usize_vec(s_lags, &nl);
    size_t *tgts = r_idx0(s_tgts, &nt);
    size_t *srcs = r_idx0(s_srcs, &nsrc);
    size_t n_out = (s_tgts == R_NilValue) ? nv : nt;
    SEXP out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)n_out));
    nthwise_status_t st = nthwise_impact_knn_asymptotic(
        db, nv, ns, lg, nl, (size_t)Rf_asInteger(s_k), tgts, nt, srcs, nsrc,
        CHAR(STRING_ELT(s_mode, 0)), CHAR(STRING_ELT(s_model, 0)),
        (size_t)Rf_asInteger(s_alg), Rf_asReal(s_p), REAL(out));
    free(db); free(lg); free(tgts); free(srcs);
    UNPROTECT(1);
    check_status(st);
    return out;
}

SEXP r_impact_neural_decay(SEXP s_data, SEXP s_lags, SEXP s_tgts, SEXP s_srcs, SEXP s_mode, SEXP s_cfg) {
    size_t ns = 0, nv = 0, nl = 0, nt = 0, nsrc = 0;
    double *db = r_mat_to_rm_f64(s_data, &ns, &nv);
    size_t *lg = r_usize_vec(s_lags, &nl);
    size_t *tgts = r_idx0(s_tgts, &nt);
    size_t *srcs = r_idx0(s_srcs, &nsrc);
    nthwise_flow_config_t fc;
    nthwise_train_config_t tc;
    parse_neural_cfgs_vec(s_cfg, &fc, &tc);
    size_t n_out = (s_tgts == R_NilValue) ? nv : nt;
    double *out_rm = (double *)xmalloc(n_out * nl * sizeof(double));
    nthwise_status_t st = nthwise_impact_neural_decay(
        db, ns, nv, lg, nl, tgts, nt, srcs, nsrc, CHAR(STRING_ELT(s_mode, 0)), &fc, &tc, out_rm);
    free(db); free(lg); free(tgts); free(srcs);
    if (st != NTHWISE_OK) { free(out_rm); check_status(st); }
    SEXP out = rm_to_r_mat_f64(out_rm, n_out, nl);
    free(out_rm);
    return out;
}

SEXP r_impact_neural(SEXP s_data, SEXP s_lags, SEXP s_tgts, SEXP s_srcs, SEXP s_mode, SEXP s_model, SEXP s_horizon, SEXP s_cfg) {
    size_t ns = 0, nv = 0, nl = 0, nt = 0, nsrc = 0;
    double *db = r_mat_to_rm_f64(s_data, &ns, &nv);
    size_t *lg = r_usize_vec(s_lags, &nl);
    size_t *tgts = r_idx0(s_tgts, &nt);
    size_t *srcs = r_idx0(s_srcs, &nsrc);
    nthwise_flow_config_t fc;
    nthwise_train_config_t tc;
    parse_neural_cfgs_vec(s_cfg, &fc, &tc);
    nthwise_impact_result_t *res = NULL;
    nthwise_status_t st = nthwise_impact_neural(
        db, ns, nv, lg, nl, tgts, nt, srcs, nsrc,
        CHAR(STRING_ELT(s_mode, 0)), CHAR(STRING_ELT(s_model, 0)), CHAR(STRING_ELT(s_horizon, 0)),
        &fc, &tc, &res);
    free(db); free(lg); free(tgts); free(srcs);
    check_status(st);
    return extract_impact_and_free(res);
}

SEXP r_impact_neural_asymptotic(SEXP s_data, SEXP s_lags, SEXP s_tgts, SEXP s_srcs, SEXP s_mode, SEXP s_model, SEXP s_cfg) {
    size_t ns = 0, nv = 0, nl = 0, nt = 0, nsrc = 0;
    double *db = r_mat_to_rm_f64(s_data, &ns, &nv);
    size_t *lg = r_usize_vec(s_lags, &nl);
    size_t *tgts = r_idx0(s_tgts, &nt);
    size_t *srcs = r_idx0(s_srcs, &nsrc);
    nthwise_flow_config_t fc;
    nthwise_train_config_t tc;
    parse_neural_cfgs_vec(s_cfg, &fc, &tc);
    size_t n_out = (s_tgts == R_NilValue) ? nv : nt;
    SEXP out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)n_out));
    nthwise_status_t st = nthwise_impact_neural_asymptotic(
        db, ns, nv, lg, nl, tgts, nt, srcs, nsrc,
        CHAR(STRING_ELT(s_mode, 0)), CHAR(STRING_ELT(s_model, 0)), &fc, &tc, REAL(out));
    free(db); free(lg); free(tgts); free(srcs);
    UNPROTECT(1);
    check_status(st);
    return out;
}

SEXP r_impact_mixed_decay(SEXP s_d, SEXP s_c, SEXP s_lags, SEXP s_tgts, SEXP s_srcs, SEXP s_mode, SEXP s_est, SEXP s_k) {
    size_t nd = 0, ns1 = 0, nc = 0, ns2 = 0, nl = 0, nt = 0, nsrc = 0;
    int64_t *dv = r_mat_to_rm_i64(s_d, &nd, &ns1);
    double *cv = r_mat_to_rm_f64(s_c, &nc, &ns2);
    size_t *lg = r_usize_vec(s_lags, &nl);
    size_t *tgts = r_idx0(s_tgts, &nt);
    size_t *srcs = r_idx0(s_srcs, &nsrc);
    size_t n_out = (s_tgts == R_NilValue) ? (nd + nc) : nt;
    double *out_rm = (double *)xmalloc(n_out * nl * sizeof(double));
    nthwise_status_t st = nthwise_impact_mixed_decay(
        dv, nd, cv, nc, ns1, lg, nl, tgts, nt, srcs, nsrc,
        CHAR(STRING_ELT(s_mode, 0)), CHAR(STRING_ELT(s_est, 0)), (size_t)Rf_asInteger(s_k), out_rm);
    free(dv); free(cv); free(lg); free(tgts); free(srcs);
    if (st != NTHWISE_OK) { free(out_rm); check_status(st); }
    SEXP out = rm_to_r_mat_f64(out_rm, n_out, nl);
    free(out_rm);
    return out;
}

SEXP r_impact_mixed(SEXP s_d, SEXP s_c, SEXP s_lags, SEXP s_tgts, SEXP s_srcs, SEXP s_mode, SEXP s_model, SEXP s_horizon, SEXP s_est, SEXP s_k) {
    size_t nd = 0, ns1 = 0, nc = 0, ns2 = 0, nl = 0, nt = 0, nsrc = 0;
    int64_t *dv = r_mat_to_rm_i64(s_d, &nd, &ns1);
    double *cv = r_mat_to_rm_f64(s_c, &nc, &ns2);
    size_t *lg = r_usize_vec(s_lags, &nl);
    size_t *tgts = r_idx0(s_tgts, &nt);
    size_t *srcs = r_idx0(s_srcs, &nsrc);
    nthwise_impact_result_t *res = NULL;
    nthwise_status_t st = nthwise_impact_mixed(
        dv, nd, cv, nc, ns1, lg, nl, tgts, nt, srcs, nsrc,
        CHAR(STRING_ELT(s_mode, 0)), CHAR(STRING_ELT(s_model, 0)), CHAR(STRING_ELT(s_horizon, 0)),
        CHAR(STRING_ELT(s_est, 0)), (size_t)Rf_asInteger(s_k), &res);
    free(dv); free(cv); free(lg); free(tgts); free(srcs);
    check_status(st);
    return extract_impact_and_free(res);
}

SEXP r_impact_mixed_asymptotic(SEXP s_d, SEXP s_c, SEXP s_lags, SEXP s_tgts, SEXP s_srcs, SEXP s_mode, SEXP s_model, SEXP s_est, SEXP s_k) {
    size_t nd = 0, ns1 = 0, nc = 0, ns2 = 0, nl = 0, nt = 0, nsrc = 0;
    int64_t *dv = r_mat_to_rm_i64(s_d, &nd, &ns1);
    double *cv = r_mat_to_rm_f64(s_c, &nc, &ns2);
    size_t *lg = r_usize_vec(s_lags, &nl);
    size_t *tgts = r_idx0(s_tgts, &nt);
    size_t *srcs = r_idx0(s_srcs, &nsrc);
    size_t n_out = (s_tgts == R_NilValue) ? (nd + nc) : nt;
    SEXP out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)n_out));
    nthwise_status_t st = nthwise_impact_mixed_asymptotic(
        dv, nd, cv, nc, ns1, lg, nl, tgts, nt, srcs, nsrc,
        CHAR(STRING_ELT(s_mode, 0)), CHAR(STRING_ELT(s_model, 0)),
        CHAR(STRING_ELT(s_est, 0)), (size_t)Rf_asInteger(s_k), REAL(out));
    free(dv); free(cv); free(lg); free(tgts); free(srcs);
    UNPROTECT(1);
    check_status(st);
    return out;
}

SEXP r_impact_mi_decay_from_conditional(SEXP s_cond, SEXP s_probs) {
    size_t nsnaps = 0, nl = 0, nn = 0, nst = 0;
    double *c4d = r_list_of_arr3_to_rm4_f64(s_cond, &nsnaps, &nl, &nn, &nst);
    SEXP pv = PROTECT(Rf_coerceVector(s_probs, REALSXP));
    if ((size_t)Rf_xlength(pv) != nsnaps) { free(c4d); UNPROTECT(1); Rf_error("snapshot_probs length must match conditional list length"); }
    double *px_rm = (double *)xmalloc(nl * nn * nst * sizeof(double));
    double *mi_rm = (double *)xmalloc(nl * nn * sizeof(double));
    nthwise_status_t st = nthwise_impact_mi_decay_from_conditional(c4d, nsnaps, nl, nn, nst, REAL(pv), px_rm, mi_rm);
    free(c4d);
    UNPROTECT(1);
    if (st != NTHWISE_OK) { free(px_rm); free(mi_rm); check_status(st); }
    SEXP s_px = PROTECT(rm_to_r_arr3_f64(px_rm, nl, nn, nst));
    SEXP s_mi = PROTECT(rm_to_r_mat_f64(mi_rm, nl, nn));
    free(px_rm); free(mi_rm);
    const char *names[2] = {"px", "mi"};
    SEXP vals[2] = {s_px, s_mi};
    SEXP out = make_named_list(2, names, vals);
    UNPROTECT(2);
    return out;
}

SEXP r_impact_pt_bayescount(SEXP s_probs, SEXP s_nt) {
    SEXP pv = PROTECT(Rf_coerceVector(s_probs, REALSXP));
    double val = 0.0;
    nthwise_status_t st = nthwise_impact_pt_bayescount(REAL(pv), (size_t)Rf_xlength(pv), (size_t)Rf_asInteger(s_nt), &val);
    UNPROTECT(1);
    check_status(st);
    return Rf_ScalarReal(val);
}

SEXP r_impact_panzeri_treves_decay_bias(SEXP s_px, SEXP s_cond, SEXP s_repeats) {
    size_t nl1 = 0, nn1 = 0, nst1 = 0, nsnaps = 0, nl2 = 0, nn2 = 0, nst2 = 0;
    double *px = r_arr3_to_rm_f64(s_px, &nl1, &nn1, &nst1);
    double *c4d = r_list_of_arr3_to_rm4_f64(s_cond, &nsnaps, &nl2, &nn2, &nst2);
    if (nl1 != nl2 || nn1 != nn2 || nst1 != nst2) { free(px); free(c4d); Rf_error("px shape must match conditional arrays"); }
    double *out_rm = (double *)xmalloc(nl1 * nn1 * sizeof(double));
    nthwise_status_t st = nthwise_impact_panzeri_treves_decay_bias(
        px, c4d, nsnaps, nl1, nn1, nst1, (size_t)Rf_asInteger(s_repeats), out_rm);
    free(px); free(c4d);
    if (st != NTHWISE_OK) { free(out_rm); check_status(st); }
    SEXP out = rm_to_r_mat_f64(out_rm, nl1, nn1);
    free(out_rm);
    return out;
}

SEXP r_impact_hellinger_distance(SEXP s_p1, SEXP s_p2) {
    size_t nl1 = 0, nn1 = 0, nst1 = 0, nl2 = 0, nn2 = 0, nst2 = 0;
    double *b1 = r_arr3_to_rm_f64(s_p1, &nl1, &nn1, &nst1);
    double *b2 = r_arr3_to_rm_f64(s_p2, &nl2, &nn2, &nst2);
    if (nl1 != nl2 || nn1 != nn2 || nst1 != nst2) { free(b1); free(b2); Rf_error("p1 and p2 shapes must match"); }
    double *out_rm = (double *)xmalloc(nl1 * nn1 * sizeof(double));
    nthwise_status_t st = nthwise_impact_hellinger_distance_curve(b1, b2, nl1, nn1, nst1, out_rm);
    free(b1); free(b2);
    if (st != NTHWISE_OK) { free(out_rm); check_status(st); }
    SEXP out = rm_to_r_mat_f64(out_rm, nl1, nn1);
    free(out_rm);
    return out;
}

SEXP r_impact_causal_impact(SEXP s_pn, SEXP s_pc, SEXP s_lags, SEXP s_model, SEXP s_horizon, SEXP s_bits) {
    size_t nl1 = 0, nn1 = 0, nst1 = 0, nl2 = 0, nn2 = 0, nst2 = 0;
    double *bn = r_arr3_to_rm_f64(s_pn, &nl1, &nn1, &nst1);
    double *bc = r_arr3_to_rm_f64(s_pc, &nl2, &nn2, &nst2);
    if (nl1 != nl2 || nn1 != nn2 || nst1 != nst2) { free(bn); free(bc); Rf_error("p_nudge and p_ctrl shapes must match"); }
    SEXP lv = (s_lags == R_NilValue) ? R_NilValue : PROTECT(Rf_coerceVector(s_lags, REALSXP));
    nthwise_causal_impact_result_t *res = NULL;
    nthwise_status_t st = nthwise_impact_causal_impact(
        bn, bc, nl1, nn1, nst1, lv == R_NilValue ? NULL : REAL(lv),
        CHAR(STRING_ELT(s_model, 0)), CHAR(STRING_ELT(s_horizon, 0)),
        Rf_asLogical(s_bits) != 0, &res);
    free(bn); free(bc);
    if (s_lags != R_NilValue) UNPROTECT(1);
    check_status(st);
    return extract_causal_impact_and_free(res);
}

SEXP r_impact_from_conditional(SEXP s_cond, SEXP s_probs, SEXP s_repeats, SEXP s_lags, SEXP s_model, SEXP s_horizon) {
    size_t nsnaps = 0, nl = 0, nn = 0, nst = 0;
    double *c4d = r_list_of_arr3_to_rm4_f64(s_cond, &nsnaps, &nl, &nn, &nst);
    SEXP pv = PROTECT(Rf_coerceVector(s_probs, REALSXP));
    if ((size_t)Rf_xlength(pv) != nsnaps) { free(c4d); UNPROTECT(1); Rf_error("snapshot_probs length must match conditional list length"); }
    bool has_rep = (s_repeats != R_NilValue);
    size_t rep = has_rep ? (size_t)Rf_asInteger(s_repeats) : 0;
    SEXP lv = (s_lags == R_NilValue) ? R_NilValue : PROTECT(Rf_coerceVector(s_lags, REALSXP));
    double *px_rm = (double *)xmalloc(nl * nn * nst * sizeof(double));
    nthwise_impact_result_t *res = NULL;
    nthwise_status_t st = nthwise_impact_from_conditional(
        c4d, REAL(pv), nsnaps, nl, nn, nst, has_rep, rep,
        lv == R_NilValue ? NULL : REAL(lv),
        CHAR(STRING_ELT(s_model, 0)), CHAR(STRING_ELT(s_horizon, 0)), &res, px_rm);
    free(c4d);
    UNPROTECT(s_lags != R_NilValue ? 2 : 1);
    if (st != NTHWISE_OK) { free(px_rm); check_status(st); }
    SEXP base = PROTECT(extract_impact_and_free(res));
    SEXP s_px = PROTECT(rm_to_r_arr3_f64(px_rm, nl, nn, nst));
    free(px_rm);
    SEXP out = PROTECT(Rf_allocVector(VECSXP, 8));
    SEXP nms = PROTECT(Rf_allocVector(STRSXP, 8));
    SEXP base_nms = Rf_getAttrib(base, R_NamesSymbol);
    for (int i = 0; i < 7; ++i) {
        SET_VECTOR_ELT(out, i, VECTOR_ELT(base, i));
        SET_STRING_ELT(nms, i, STRING_ELT(base_nms, i));
    }
    SET_VECTOR_ELT(out, 7, s_px);
    SET_STRING_ELT(nms, 7, Rf_mkChar("px"));
    Rf_setAttrib(out, R_NamesSymbol, nms);
    UNPROTECT(4);
    return out;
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

SEXP r_epid_amalgamate_pid(SEXP s_atoms, SEXP s_focal_idx) {
    SEXP nms = Rf_getAttrib(s_atoms, R_NamesSymbol);
    if (nms == R_NilValue || TYPEOF(nms) != STRSXP) {
        Rf_error("nthwise: amalgamate_multivariate_pid expects a named numeric vector of atoms");
    }
    int fidx = Rf_asInteger(s_focal_idx);
    if (fidx < 1) {
        Rf_error("nthwise: R focal_idx must be >= 1");
    }
    SEXP vals = PROTECT(Rf_coerceVector(s_atoms, REALSXP));
    size_t n = (size_t)Rf_xlength(vals);
    const char **labels = (const char **)xmalloc(n * sizeof(const char *));
    for (size_t i = 0; i < n; ++i) {
        labels[i] = CHAR(STRING_ELT(nms, (R_xlen_t)i));
    }
    nthwise_amalgamated_pid_t res;
    nthwise_status_t st = nthwise_epid_amalgamate_pid_from_labels(labels, REAL(vals), n, (size_t)(fidx - 1), &res);
    free(labels);
    UNPROTECT(1);
    check_status(st);
    const char *names[4] = {"unique_source", "unique_remainder", "redundant", "synergistic"};
    SEXP out_v[4];
    out_v[0] = PROTECT(Rf_ScalarReal(res.unique_source));
    out_v[1] = PROTECT(Rf_ScalarReal(res.unique_remainder));
    out_v[2] = PROTECT(Rf_ScalarReal(res.redundant));
    out_v[3] = PROTECT(Rf_ScalarReal(res.synergistic));
    SEXP out = make_named_list(4, names, out_v);
    UNPROTECT(4);
    return out;
}

/* =========================================================================
 * R native routine registration
 * ========================================================================= */

static const R_CallMethodDef CallEntries[] = {
    {"r_nthwise_version", (DL_FUNC)&r_nthwise_version, 0},
    {"r_representational_complexity", (DL_FUNC)&r_representational_complexity, 2},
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
    {"r_discrete_alpha_synergistic_entropy", (DL_FUNC)&r_discrete_alpha_synergistic_entropy, 5},
    {"r_discrete_partial_entropy_spectra", (DL_FUNC)&r_discrete_partial_entropy_spectra, 4},
    {"r_discrete_partial_kl_spectra", (DL_FUNC)&r_discrete_partial_kl_spectra, 5},
    {"r_discrete_partial_tc_spectra", (DL_FUNC)&r_discrete_partial_tc_spectra, 4},
    {"r_discrete_partial_info_spectra", (DL_FUNC)&r_discrete_partial_info_spectra, 6},
    {"r_discrete_lz_complexity", (DL_FUNC)&r_discrete_lz_complexity, 1},
    {"r_discrete_lz_mi", (DL_FUNC)&r_discrete_lz_mi, 2},
    {"r_discrete_cond_lz_complexity", (DL_FUNC)&r_discrete_cond_lz_complexity, 2},
    {"r_discrete_cross_lz_complexity", (DL_FUNC)&r_discrete_cross_lz_complexity, 3},
    {"r_discrete_lz_tc", (DL_FUNC)&r_discrete_lz_tc, 1},
    {"r_discrete_lz_delta_k", (DL_FUNC)&r_discrete_lz_delta_k, 2},
    {"r_discrete_lz_dtc", (DL_FUNC)&r_discrete_lz_dtc, 1},
    {"r_discrete_lz_sinfo", (DL_FUNC)&r_discrete_lz_sinfo, 1},
    {"r_discrete_lz_oinfo", (DL_FUNC)&r_discrete_lz_oinfo, 1},
    {"r_discrete_maxent_dist", (DL_FUNC)&r_discrete_maxent_dist, 5},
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
    {"r_gaussian_local_cond_ent", (DL_FUNC)&r_gaussian_local_cond_ent, 4},
    {"r_gaussian_mi", (DL_FUNC)&r_gaussian_mi, 3},
    {"r_gaussian_local_mi", (DL_FUNC)&r_gaussian_local_mi, 4},
    {"r_gaussian_cmi", (DL_FUNC)&r_gaussian_cmi, 4},
    {"r_gaussian_local_cmi", (DL_FUNC)&r_gaussian_local_cmi, 5},
    {"r_gaussian_kl", (DL_FUNC)&r_gaussian_kl, 4},
    {"r_gaussian_local_kl", (DL_FUNC)&r_gaussian_local_kl, 3},
    {"r_gaussian_tc", (DL_FUNC)&r_gaussian_tc, 2},
    {"r_gaussian_local_tc", (DL_FUNC)&r_gaussian_local_tc, 3},
    {"r_gaussian_delta_k", (DL_FUNC)&r_gaussian_delta_k, 3},
    {"r_gaussian_local_delta_k", (DL_FUNC)&r_gaussian_local_delta_k, 4},
    {"r_gaussian_sinfo", (DL_FUNC)&r_gaussian_sinfo, 2},
    {"r_gaussian_local_sinfo", (DL_FUNC)&r_gaussian_local_sinfo, 3},
    {"r_gaussian_dtc", (DL_FUNC)&r_gaussian_dtc, 2},
    {"r_gaussian_local_dtc", (DL_FUNC)&r_gaussian_local_dtc, 3},
    {"r_gaussian_oinfo", (DL_FUNC)&r_gaussian_oinfo, 2},
    {"r_gaussian_local_oinfo", (DL_FUNC)&r_gaussian_local_oinfo, 3},
    {"r_gaussian_neg_oinfo", (DL_FUNC)&r_gaussian_neg_oinfo, 2},
    {"r_gaussian_desc", (DL_FUNC)&r_gaussian_desc, 2},
    {"r_gaussian_local_desc", (DL_FUNC)&r_gaussian_local_desc, 3},
    {"r_gaussian_coinfo", (DL_FUNC)&r_gaussian_coinfo, 2},
    {"r_gaussian_local_coinfo", (DL_FUNC)&r_gaussian_local_coinfo, 3},
    {"r_gaussian_tse", (DL_FUNC)&r_gaussian_tse, 3},
    {"r_gaussian_connected_info", (DL_FUNC)&r_gaussian_connected_info, 3},
    {"r_gaussian_ped", (DL_FUNC)&r_gaussian_ped, 3},
    {"r_gaussian_pid", (DL_FUNC)&r_gaussian_pid, 5},
    {"r_gaussian_phiid", (DL_FUNC)&r_gaussian_phiid, 5},
    {"r_gaussian_gid", (DL_FUNC)&r_gaussian_gid, 4},
    {"r_gaussian_idep_pid", (DL_FUNC)&r_gaussian_idep_pid, 5},
    {"r_gaussian_alpha_synergistic_entropy", (DL_FUNC)&r_gaussian_alpha_synergistic_entropy, 7},
    {"r_gaussian_partial_entropy_spectra", (DL_FUNC)&r_gaussian_partial_entropy_spectra, 6},
    {"r_gaussian_partial_kl_spectra", (DL_FUNC)&r_gaussian_partial_kl_spectra, 7},
    {"r_gaussian_partial_tc_spectra", (DL_FUNC)&r_gaussian_partial_tc_spectra, 6},
    {"r_gaussian_partial_info_spectra", (DL_FUNC)&r_gaussian_partial_info_spectra, 7},
    {"r_gaussian_fftfreqs_hz", (DL_FUNC)&r_gaussian_fftfreqs_hz, 2},
    {"r_gaussian_construct_csd_tensor", (DL_FUNC)&r_gaussian_construct_csd_tensor, 4},
    {"r_gaussian_diff_ent_rate", (DL_FUNC)&r_gaussian_diff_ent_rate, 4},
    {"r_gaussian_mi_rate", (DL_FUNC)&r_gaussian_mi_rate, 5},
    {"r_gaussian_tc_rate", (DL_FUNC)&r_gaussian_tc_rate, 4},
    {"r_gaussian_k_wms_rate", (DL_FUNC)&r_gaussian_k_wms_rate, 5},
    {"r_gaussian_dtc_rate", (DL_FUNC)&r_gaussian_dtc_rate, 4},
    {"r_gaussian_sinfo_rate", (DL_FUNC)&r_gaussian_sinfo_rate, 4},
    {"r_gaussian_oinfo_rate", (DL_FUNC)&r_gaussian_oinfo_rate, 4},
    {"r_gaussian_maxent_cov", (DL_FUNC)&r_gaussian_maxent_cov, 5},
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
    {"r_knn_tse", (DL_FUNC)&r_knn_tse, 6},
    {"r_knn_connected_info", (DL_FUNC)&r_knn_connected_info, 5},
    {"r_knn_local_precompute_sources", (DL_FUNC)&r_knn_local_precompute_sources, 3},
    {"r_knn_ped", (DL_FUNC)&r_knn_ped, 4},
    {"r_knn_pid", (DL_FUNC)&r_knn_pid, 7},
    {"r_knn_phiid", (DL_FUNC)&r_knn_phiid, 7},
    {"r_knn_gid", (DL_FUNC)&r_knn_gid, 5},
    {"r_knn_idep_pid", (DL_FUNC)&r_knn_idep_pid, 9},
    {"r_knn_alpha_synergistic_entropy", (DL_FUNC)&r_knn_alpha_synergistic_entropy, 8},
    {"r_knn_partial_entropy_spectra", (DL_FUNC)&r_knn_partial_entropy_spectra, 7},
    {"r_knn_partial_kl_spectra", (DL_FUNC)&r_knn_partial_kl_spectra, 8},
    {"r_knn_partial_tc_spectra", (DL_FUNC)&r_knn_partial_tc_spectra, 7},
    {"r_knn_partial_info_spectra", (DL_FUNC)&r_knn_partial_info_spectra, 8},
    {"r_knn_sample_entropy", (DL_FUNC)&r_knn_sample_entropy, 6},
    {"r_knn_cross_sample_entropy", (DL_FUNC)&r_knn_cross_sample_entropy, 6},
    {"r_knn_diff_ent_rate", (DL_FUNC)&r_knn_diff_ent_rate, 5},
    {"r_knn_mi_rate", (DL_FUNC)&r_knn_mi_rate, 6},
    {"r_knn_tc_rate", (DL_FUNC)&r_knn_tc_rate, 5},
    {"r_knn_dtc_rate", (DL_FUNC)&r_knn_dtc_rate, 5},
    {"r_knn_sinfo_rate", (DL_FUNC)&r_knn_sinfo_rate, 5},
    {"r_knn_oinfo_rate", (DL_FUNC)&r_knn_oinfo_rate, 5},

    {"r_neural_flow_new", (DL_FUNC)&r_neural_flow_new, 5},
    {"r_neural_flow_fit", (DL_FUNC)&r_neural_flow_fit, 7},
    {"r_neural_flow_log_prob", (DL_FUNC)&r_neural_flow_log_prob, 3},
    {"r_neural_flow_evaluate", (DL_FUNC)&r_neural_flow_evaluate, 3},
    {"r_neural_flow_sample", (DL_FUNC)&r_neural_flow_sample, 4},
    {"r_neural_diff_ent", (DL_FUNC)&r_neural_diff_ent, 8},
    {"r_neural_cond_ent", (DL_FUNC)&r_neural_cond_ent, 4},
    {"r_neural_mi", (DL_FUNC)&r_neural_mi, 9},
    {"r_neural_cmi", (DL_FUNC)&r_neural_cmi, 5},
    {"r_neural_kl", (DL_FUNC)&r_neural_kl, 4},
    {"r_neural_tc", (DL_FUNC)&r_neural_tc, 8},
    {"r_neural_dtc", (DL_FUNC)&r_neural_dtc, 3},
    {"r_neural_sinfo", (DL_FUNC)&r_neural_sinfo, 3},
    {"r_neural_oinfo", (DL_FUNC)&r_neural_oinfo, 8},
    {"r_neural_higher_order", (DL_FUNC)&r_neural_higher_order, 3},
    {"r_neural_desc", (DL_FUNC)&r_neural_desc, 3},
    {"r_neural_coinfo", (DL_FUNC)&r_neural_coinfo, 3},
    {"r_neural_tse", (DL_FUNC)&r_neural_tse, 5},
    {"r_neural_connected_info", (DL_FUNC)&r_neural_connected_info, 7},
    {"r_neural_ped", (DL_FUNC)&r_neural_ped, 3},
    {"r_neural_pid", (DL_FUNC)&r_neural_pid, 10},
    {"r_neural_phiid", (DL_FUNC)&r_neural_phiid, 5},
    {"r_neural_gid", (DL_FUNC)&r_neural_gid, 4},
    {"r_neural_idep_pid", (DL_FUNC)&r_neural_idep_pid, 7},
    {"r_neural_alpha_synergistic_entropy", (DL_FUNC)&r_neural_alpha_synergistic_entropy, 7},
    {"r_neural_partial_entropy_spectra", (DL_FUNC)&r_neural_partial_entropy_spectra, 6},
    {"r_neural_partial_kl_spectra", (DL_FUNC)&r_neural_partial_kl_spectra, 7},
    {"r_neural_partial_tc_spectra", (DL_FUNC)&r_neural_partial_tc_spectra, 6},
    {"r_neural_partial_info_spectra", (DL_FUNC)&r_neural_partial_info_spectra, 7},
    {"r_neural_diff_ent_rate", (DL_FUNC)&r_neural_diff_ent_rate, 4},
    {"r_neural_mi_rate", (DL_FUNC)&r_neural_mi_rate, 5},
    {"r_neural_tc_rate", (DL_FUNC)&r_neural_tc_rate, 4},
    {"r_neural_dtc_rate", (DL_FUNC)&r_neural_dtc_rate, 4},
    {"r_neural_sinfo_rate", (DL_FUNC)&r_neural_sinfo_rate, 4},
    {"r_neural_oinfo_rate", (DL_FUNC)&r_neural_oinfo_rate, 4},

    {"r_mixed_shannon_entropy", (DL_FUNC)&r_mixed_shannon_entropy, 4},
    {"r_mixed_cond_ent", (DL_FUNC)&r_mixed_cond_ent, 5},
    {"r_mixed_mi", (DL_FUNC)&r_mixed_mi, 4},
    {"r_mixed_cmi", (DL_FUNC)&r_mixed_cmi, 7},
    {"r_mixed_kl", (DL_FUNC)&r_mixed_kl, 6},
    {"r_mixed_tc", (DL_FUNC)&r_mixed_tc, 5},
    {"r_mixed_dtc", (DL_FUNC)&r_mixed_dtc, 5},
    {"r_mixed_sinfo", (DL_FUNC)&r_mixed_sinfo, 5},
    {"r_mixed_oinfo", (DL_FUNC)&r_mixed_oinfo, 5},
    {"r_mixed_desc", (DL_FUNC)&r_mixed_desc, 5},
    {"r_mixed_coinfo", (DL_FUNC)&r_mixed_coinfo, 5},
    {"r_mixed_tse", (DL_FUNC)&r_mixed_tse, 7},
    {"r_mixed_connected_info", (DL_FUNC)&r_mixed_connected_info, 7},
    {"r_mixed_ped", (DL_FUNC)&r_mixed_ped, 5},
    {"r_mixed_pid", (DL_FUNC)&r_mixed_pid, 7},
    {"r_mixed_phiid", (DL_FUNC)&r_mixed_phiid, 7},
    {"r_mixed_gid", (DL_FUNC)&r_mixed_gid, 7},
    {"r_mixed_idep_pid", (DL_FUNC)&r_mixed_idep_pid, 9},
    {"r_mixed_alpha_synergistic_entropy", (DL_FUNC)&r_mixed_alpha_synergistic_entropy, 9},
    {"r_mixed_partial_entropy_spectra", (DL_FUNC)&r_mixed_partial_entropy_spectra, 8},
    {"r_mixed_partial_kl_spectra", (DL_FUNC)&r_mixed_partial_kl_spectra, 10},
    {"r_mixed_partial_tc_spectra", (DL_FUNC)&r_mixed_partial_tc_spectra, 8},
    {"r_mixed_partial_info_spectra", (DL_FUNC)&r_mixed_partial_info_spectra, 9},
    {"r_mixed_shannon_ent_rate", (DL_FUNC)&r_mixed_shannon_ent_rate, 6},
    {"r_mixed_mi_rate", (DL_FUNC)&r_mixed_mi_rate, 7},
    {"r_mixed_tc_rate", (DL_FUNC)&r_mixed_tc_rate, 6},
    {"r_mixed_dtc_rate", (DL_FUNC)&r_mixed_dtc_rate, 6},
    {"r_mixed_sinfo_rate", (DL_FUNC)&r_mixed_sinfo_rate, 6},
    {"r_mixed_oinfo_rate", (DL_FUNC)&r_mixed_oinfo_rate, 6},

    {"r_impact_fit_decay_curve", (DL_FUNC)&r_impact_fit_decay_curve, 4},
    {"r_impact_fit_decay_matrix", (DL_FUNC)&r_impact_fit_decay_matrix, 4},
    {"r_impact_node_roles", (DL_FUNC)&r_impact_node_roles, 2},
    {"r_impact_exact_markov_decay", (DL_FUNC)&r_impact_exact_markov_decay, 5},
    {"r_impact_exact_markov", (DL_FUNC)&r_impact_exact_markov, 7},
    {"r_impact_exact_markov_partitioned", (DL_FUNC)&r_impact_exact_markov_partitioned, 8},
    {"r_impact_discrete_decay", (DL_FUNC)&r_impact_discrete_decay, 6},
    {"r_impact_discrete", (DL_FUNC)&r_impact_discrete, 8},
    {"r_impact_discrete_partitioned", (DL_FUNC)&r_impact_discrete_partitioned, 10},
    {"r_impact_discrete_asymptotic", (DL_FUNC)&r_impact_discrete_asymptotic, 7},
    {"r_impact_gaussian_decay", (DL_FUNC)&r_impact_gaussian_decay, 5},
    {"r_impact_gaussian", (DL_FUNC)&r_impact_gaussian, 7},
    {"r_impact_gaussian_asymptotic", (DL_FUNC)&r_impact_gaussian_asymptotic, 6},
    {"r_impact_knn_decay", (DL_FUNC)&r_impact_knn_decay, 8},
    {"r_impact_knn", (DL_FUNC)&r_impact_knn, 10},
    {"r_impact_knn_asymptotic", (DL_FUNC)&r_impact_knn_asymptotic, 9},
    {"r_impact_neural_decay", (DL_FUNC)&r_impact_neural_decay, 6},
    {"r_impact_neural", (DL_FUNC)&r_impact_neural, 8},
    {"r_impact_neural_asymptotic", (DL_FUNC)&r_impact_neural_asymptotic, 7},
    {"r_impact_mixed_decay", (DL_FUNC)&r_impact_mixed_decay, 8},
    {"r_impact_mixed", (DL_FUNC)&r_impact_mixed, 10},
    {"r_impact_mixed_asymptotic", (DL_FUNC)&r_impact_mixed_asymptotic, 9},
    {"r_impact_mi_decay_from_conditional", (DL_FUNC)&r_impact_mi_decay_from_conditional, 2},
    {"r_impact_pt_bayescount", (DL_FUNC)&r_impact_pt_bayescount, 2},
    {"r_impact_panzeri_treves_decay_bias", (DL_FUNC)&r_impact_panzeri_treves_decay_bias, 3},
    {"r_impact_hellinger_distance", (DL_FUNC)&r_impact_hellinger_distance, 2},
    {"r_impact_causal_impact", (DL_FUNC)&r_impact_causal_impact, 6},
    {"r_impact_from_conditional", (DL_FUNC)&r_impact_from_conditional, 6},

    {"r_epid_acib", (DL_FUNC)&r_epid_acib, 8},
    {"r_epid_cap_cardinality", (DL_FUNC)&r_epid_cap_cardinality, 2},
    {"r_epid_pair", (DL_FUNC)&r_epid_pair, 12},
    {"r_epid_network", (DL_FUNC)&r_epid_network, 9},
    {"r_epid_amalgamate_pid", (DL_FUNC)&r_epid_amalgamate_pid, 2},

    {NULL, NULL, 0}
};

void R_init_nthwise(DllInfo *dll) {
    R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
}
