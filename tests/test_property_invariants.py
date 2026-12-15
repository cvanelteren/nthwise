"""Deterministic randomized property tests across nthwise's core mathematical invariants.

Set NTHWISE_PROPERTY_TRIALS to scale up the trial count for deeper local fuzz sweeps.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
from nthwise import discrete, epid, gaussian, impact, knn, lattices, mixed
from nthwise.discrete import decompositions as d_dec
from nthwise.discrete import utils as d_utils
from scipy.special import digamma

TRIALS = int(os.environ.get("NTHWISE_PROPERTY_TRIALS", "16"))


def _random_discrete_dist(rng: np.random.Generator, n_vars: int, sparse: bool = False):
    card = int(rng.integers(2, 4))
    states = [tuple(int(x) for x in s) for s in np.ndindex(*([card] * n_vars))]
    if sparse:
        keep = rng.choice(len(states), size=max(2, len(states) // 2), replace=False)
        states = [states[i] for i in keep]
    mode = int(rng.integers(0, 3))
    if mode == 0:
        weights = rng.dirichlet(np.ones(len(states)))
    elif mode == 1:
        # Skewed dynamic range (1e-8 to 1)
        logw = rng.uniform(-16.0, 0.0, size=len(states))
        weights = np.exp(logw)
        weights /= weights.sum()
    else:
        # Near-independent product with a tiny perturbation
        margs = [rng.dirichlet(np.ones(card)) for _ in range(n_vars)]
        weights = np.array(
            [np.prod([margs[v][s[v]] for v in range(n_vars)]) for s in states],
            dtype=np.float64,
        )
        if len(weights) >= 2:
            eps = min(1e-10, 0.25 * float(weights.min()))
            weights[0] += eps
            weights[1] -= eps
        weights /= weights.sum()
    return {s: float(w) for s, w in zip(states, weights)}


def _random_pd_cov(rng: np.random.Generator, d: int, ill_conditioned: bool = False):
    q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    if ill_conditioned:
        eigs = np.geomspace(1e-8, 1.0, d)
    else:
        eigs = rng.uniform(0.2, 4.0, size=d)
    cov = (q * eigs) @ q.T
    return 0.5 * (cov + cov.T)


def _bruteforce_ksg_mi(
    x: np.ndarray, y: np.ndarray, k: int, algorithm: int, p: float
) -> float:
    """Independent O(n^2) NumPy reference for KSG-1 and KSG-2 MI in nats."""
    n = x.shape[1]

    def pairwise_lp(a: np.ndarray) -> np.ndarray:
        diff = np.abs(a[:, :, None] - a[:, None, :])  # (d, n, n)
        if np.isinf(p):
            return diff.max(axis=0)
        return (diff**p).sum(axis=0) ** (1.0 / p)

    dx = pairwise_lp(x)
    dy = pairwise_lp(y)
    dz = np.maximum(dx, dy)
    order = np.argsort(dz, axis=1, kind="mergesort")
    kth = order[:, k]
    if algorithm == 1:
        eps = dz[np.arange(n), kth]
        nx = (dx < eps[:, None]).sum(axis=1) - 1
        ny = (dy < eps[:, None]).sum(axis=1) - 1
        return float(
            digamma(k) + digamma(n) - np.mean(digamma(nx + 1) + digamma(ny + 1))
        )
    ex = np.maximum.reduce(
        [dx[np.arange(n), order[:, j]] for j in range(1, k + 1)], axis=0
    )
    ey = np.maximum.reduce(
        [dy[np.arange(n), order[:, j]] for j in range(1, k + 1)], axis=0
    )
    nx = (dx <= ex[:, None]).sum(axis=1) - 1
    ny = (dy <= ey[:, None]).sum(axis=1) - 1
    return float(
        digamma(k) - 1.0 / k + digamma(n) - np.mean(digamma(nx) + digamma(ny))
    )


def test_kdtree_ksg_matches_bruteforce_randomized():
    rng = np.random.default_rng(20261214)
    norms = [1.0, 1.5, 2.0, 3.0, np.inf]
    for trial in range(TRIALS):
        dx = int(rng.integers(1, 3))
        dy = int(rng.integers(1, 3))
        n = int(rng.integers(24, 52))
        k = int(rng.integers(1, 5))
        scale = float(10.0 ** rng.choice([-40, 0, 40]))
        data = rng.standard_normal((dx + dy, n)) * scale
        ix = tuple(range(dx))
        iy = tuple(range(dx, dx + dy))
        p = norms[trial % len(norms)]
        for alg in (1, 2):
            _, actual = knn.mutual_information(ix, iy, k, data, algorithm=alg, p=p)
            ref = _bruteforce_ksg_mi(data[:dx], data[dx:], k, alg, p)
            assert actual == pytest.approx(ref, rel=1e-12, abs=1e-12)


def test_discrete_information_algebra_and_invariances():
    rng = np.random.default_rng(20261215)
    for trial in range(TRIALS):
        n_vars = 3
        p = _random_discrete_dist(rng, n_vars, sparse=(trial % 2 == 1))

        # Non-negativity and exact chain rules
        h012 = discrete.shannon_entropy(p)[1]
        h0 = discrete.shannon_entropy(d_utils.get_marginal_distribution((0,), p))[1]
        h1 = discrete.shannon_entropy(d_utils.get_marginal_distribution((1,), p))[1]
        h01 = discrete.shannon_entropy(d_utils.get_marginal_distribution((0, 1), p))[1]
        h0_g_1 = discrete.conditional_entropy((0,), (1,), p)[1]
        h1_g_0 = discrete.conditional_entropy((1,), (0,), p)[1]
        mi01 = discrete.mutual_information((0,), (1,), p)[1]
        mi0_12 = discrete.mutual_information((0,), (1, 2), p)[1]
        mi02 = discrete.mutual_information((0,), (2,), p)[1]
        cmi01_2 = discrete.conditional_mutual_information((0,), (1,), (2,), p)[1]

        assert h012 >= -1e-14
        assert mi01 >= -1e-14
        assert cmi01_2 >= -1e-14
        assert h01 == pytest.approx(h0 + h1_g_0, abs=1e-12)
        assert h01 == pytest.approx(h1 + h0_g_1, abs=1e-12)
        assert mi01 == pytest.approx(h0 - h0_g_1, abs=1e-12)
        assert mi0_12 == pytest.approx(mi02 + cmi01_2, abs=1e-12)

        tc = discrete.total_correlation(p)[1]
        dtc = discrete.dual_total_correlation(p)[1]
        s_info = discrete.s_information(p)[1]
        o_info = discrete.o_information(p)[1]
        desc = discrete.description_complexity(p)[1]
        assert tc >= -1e-14 and dtc >= -1e-14
        assert s_info == pytest.approx(tc + dtc, abs=1e-12)
        assert o_info == pytest.approx(tc - dtc, abs=1e-12)
        assert desc == pytest.approx(dtc / n_vars, abs=1e-12)

        # Invariance under adding off-grid 0.0-mass states and symbol relabeling
        p_zero = dict(p)
        p_zero[(99, 99, 99)] = 0.0
        assert discrete.mutual_information((0,), (1,), p_zero)[1] == pytest.approx(
            mi01, abs=1e-13
        )
        assert discrete.conditional_mutual_information((0,), (1,), (2,), p_zero)[
            1
        ] == pytest.approx(cmi01_2, abs=1e-13)
        assert discrete.total_correlation(p_zero)[1] == pytest.approx(tc, abs=1e-13)

        p_str = {tuple(f"s{x}" for x in s): w for s, w in p.items()}
        assert discrete.total_correlation(p_str)[1] == pytest.approx(tc, abs=1e-13)
        assert discrete.o_information(p_str)[1] == pytest.approx(o_info, abs=1e-13)

        # PID conservation across all 5 redundancy definitions + PED conservation
        mi_01_2 = discrete.mutual_information((0, 1), (2,), p)[1]
        mi_0_2 = discrete.mutual_information((0,), (2,), p)[1]
        mi_1_2 = discrete.mutual_information((1,), (2,), p)[1]
        for method in ("mmi", "imin", "ipm", "isx"):
            _, avg = discrete.partial_information_decomposition((0, 1), (2,), p, method)
            assert sum(avg.values()) == pytest.approx(mi_01_2, abs=1e-11)
            assert avg[((0,),)] + avg[((0,), (1,))] == pytest.approx(mi_0_2, abs=1e-11)
            assert avg[((1,),)] + avg[((0,), (1,))] == pytest.approx(mi_1_2, abs=1e-11)
        idep = d_dec.idep_partial_information_decomposition(((0,), (1,)), (2,), p)
        assert (
            idep["red"] + idep["unq0"] + idep["unq1"] + idep["syn"]
            == pytest.approx(mi_01_2, abs=1e-9)
        )
        for ped_method in ("hsx", "hmin"):
            _, ped_avg = discrete.partial_entropy_decomposition(p, ped_method)
            assert sum(ped_avg.values()) == pytest.approx(h012, abs=1e-11)

        # Connected information conservation and non-negativity
        if trial < 8:
            ci = discrete.connected_information(p)
            assert all(v >= -1e-9 for v in ci)
            assert sum(ci) == pytest.approx(tc, abs=1e-8)


def test_gaussian_algebra_unit_and_permutation_invariances():
    rng = np.random.default_rng(20261216)
    for trial in range(TRIALS):
        d = int(rng.integers(3, 6))
        cov = _random_pd_cov(rng, d, ill_conditioned=(trial % 3 == 0))
        cov_prior = _random_pd_cov(rng, d, ill_conditioned=False)

        # Chain rules
        h_all = gaussian.differential_entropy(cov)
        h_x = gaussian.differential_entropy(cov, idxs=(0, 1))
        h_y = gaussian.differential_entropy(cov, idxs=(2,))
        h_xy = gaussian.differential_entropy(cov, idxs=(0, 1, 2))
        h_x_g_y = gaussian.conditional_entropy((0, 1), (2,), cov)
        mi_xy = gaussian.mutual_information((0, 1), (2,), cov)
        mi_0_12 = gaussian.mutual_information((0,), (1, 2), cov)
        mi_02 = gaussian.mutual_information((0,), (2,), cov)
        cmi_01_2 = gaussian.conditional_mutual_information((0,), (1,), (2,), cov)

        assert h_xy == pytest.approx(h_y + h_x_g_y, rel=1e-10, abs=1e-10)
        assert mi_xy == pytest.approx(h_x - h_x_g_y, rel=1e-10, abs=1e-10)
        assert mi_0_12 == pytest.approx(mi_02 + cmi_01_2, rel=1e-10, abs=1e-10)

        tc = gaussian.total_correlation(cov)
        dtc = gaussian.dual_total_correlation(cov)
        s_info = gaussian.s_information(cov)
        o_info = gaussian.o_information(cov)
        desc = gaussian.description_complexity(cov)
        co_info = gaussian.co_information(cov)
        kl = gaussian.kullback_leibler_divergence(cov, cov_prior)
        assert tc >= -1e-12 and dtc >= -1e-12 and kl >= -1e-12
        assert s_info == pytest.approx(tc + dtc, rel=1e-10, abs=1e-10)
        assert o_info == pytest.approx(tc - dtc, rel=1e-10, abs=1e-10)
        assert desc == pytest.approx(dtc / d, rel=1e-10, abs=1e-10)

        # Permutation invariance
        perm = rng.permutation(d)
        cov_p = cov[np.ix_(perm, perm)]
        cov_prior_p = cov_prior[np.ix_(perm, perm)]
        assert gaussian.differential_entropy(cov_p) == pytest.approx(
            h_all, rel=1e-10, abs=1e-10
        )
        assert gaussian.total_correlation(cov_p) == pytest.approx(
            tc, rel=1e-10, abs=1e-10
        )
        assert gaussian.o_information(cov_p) == pytest.approx(
            o_info, rel=1e-10, abs=1e-10
        )
        assert gaussian.co_information(cov_p) == pytest.approx(
            co_info, rel=1e-10, abs=1e-10
        )
        assert gaussian.kullback_leibler_divergence(cov_p, cov_prior_p) == pytest.approx(
            kl, rel=1e-10, abs=1e-10
        )

        # Extreme unit-rescaling invariance (1e-120 .. 1e120)
        exponents = rng.uniform(-120.0, 120.0, size=d)
        scales = 2.0 ** np.round(exponents)
        cov_s = (scales[:, None] * cov) * scales[None, :]
        cov_prior_s = (scales[:, None] * cov_prior) * scales[None, :]
        log_det_shift = float(np.sum(np.log(scales)))
        assert gaussian.differential_entropy(cov_s) == pytest.approx(
            h_all + log_det_shift, rel=1e-10, abs=1e-9
        )
        assert gaussian.conditional_entropy((0, 1), (2,), cov_s) == pytest.approx(
            h_x_g_y + float(np.log(scales[0]) + np.log(scales[1])), rel=1e-10, abs=1e-9
        )
        assert gaussian.total_correlation(cov_s) == pytest.approx(
            tc, rel=1e-10, abs=1e-10
        )
        assert gaussian.o_information(cov_s) == pytest.approx(
            o_info, rel=1e-10, abs=1e-10
        )
        assert gaussian.kullback_leibler_divergence(cov_s, cov_prior_s) == pytest.approx(
            kl, rel=1e-10, abs=1e-10
        )

        # MaxEnt covariance symmetry and constrained marginal match
        if trial < 8:
            cliques = [tuple(range(i, i + 2)) for i in range(d - 1)]
            me = gaussian.constrained_maximum_entropy_covariance(
                cov, marginal_constraints=cliques
            )
            np.testing.assert_array_equal(me, me.T)
            for c in cliques:
                np.testing.assert_allclose(
                    me[np.ix_(c, c)], cov[np.ix_(c, c)], rtol=1e-6, atol=1e-6
                )


def test_epid_permutation_relabeling_and_conservation_invariants():
    rng = np.random.default_rng(20261217)
    alphas = [0.0, 5e-324, 1e-12, 0.5, 5.0]
    for trial in range(min(TRIALS, 10)):
        p_vars = 4
        n_samples = 120
        data = rng.integers(0, 3, size=(p_vars, n_samples), dtype=np.int64)
        # Inject coupling between variables 0, 1, 2 -> 3
        data[3] = (data[0] ^ data[1]) % 3
        mask = rng.random(n_samples) < 0.25
        data[3, mask] = data[2, mask]
        alpha = alphas[trial % len(alphas)]

        perm = rng.permutation(n_samples)
        r1 = epid.acib_embedding(data[0], data[3], data[1:3], alpha=alpha)
        r2 = epid.acib_embedding(
            data[0, perm], data[3, perm], data[1:3, perm], alpha=alpha
        )
        assert r1["k_realized"] == r2["k_realized"]
        assert r1["cmi_full"] == pytest.approx(r2["cmi_full"], abs=1e-12)
        assert r1["cmi_embedded"] == pytest.approx(r2["cmi_embedded"], abs=1e-12)
        assert r1["relative_cmi_loss"] == pytest.approx(
            r2["relative_cmi_loss"], abs=1e-12
        )
        assert np.isfinite(r1["cmi_embedded"]) and r1["cmi_embedded"] >= -1e-12

        # Relabeling invariance via monotonic label map
        relabeled = np.array([[f"cat_{v}" for v in row] for row in data], dtype=object)
        pair_int = epid.epid_pair(data, 0, 3, alpha=alpha, redundancy="mmi")
        pair_str = epid.epid_pair(relabeled, 0, 3, alpha=alpha, redundancy="mmi")
        for key in (
            "redundant",
            "unique_source",
            "unique_remainder",
            "synergistic",
            "total_mi",
            "cmi",
        ):
            assert pair_int[key] == pytest.approx(pair_str[key], abs=1e-12)
        atom_sum = (
            pair_int["redundant"]
            + pair_int["unique_source"]
            + pair_int["unique_remainder"]
            + pair_int["synergistic"]
        )
        assert atom_sum == pytest.approx(pair_int["total_mi"], abs=1e-11)

        if trial < 4:
            net = epid.epid_network(data, alpha=alpha, redundancy="mmi")
            np.testing.assert_array_equal(np.diag(net["total_mi"]), np.zeros(p_vars))
            assert net["total_mi"][0, 3] == pytest.approx(
                pair_int["total_mi"], abs=1e-12
            )
            assert net["redundant"][0, 3] == pytest.approx(
                pair_int["redundant"], abs=1e-12
            )


def test_knn_and_mixed_scale_and_permutation_invariances():
    rng = np.random.default_rng(20261218)
    for trial in range(min(TRIALS, 8)):
        n = 60
        x = rng.standard_normal((3, n))
        x[2] = 0.6 * x[0] - 0.5 * x[1] + 0.3 * rng.standard_normal(n)
        perm = rng.permutation(n)
        scale = float(2.0 ** rng.integers(-25, 26))

        # KNN permutation & unit-scale invariants
        _, h = knn.differential_entropy(x, k=3)
        _, h_p = knn.differential_entropy(x[:, perm], k=3)
        _, h_s = knn.differential_entropy(x * scale, k=3)
        assert h_p == pytest.approx(h, abs=1e-12)
        assert h_s == pytest.approx(h + 3.0 * np.log(scale), rel=1e-11, abs=1e-11)

        _, tc = knn.total_correlation(x, k=3)
        _, tc_p = knn.total_correlation(x[:, perm], k=3)
        _, tc_s = knn.total_correlation(x * scale, k=3)
        assert tc_p == pytest.approx(tc, abs=1e-12)
        assert tc_s == pytest.approx(tc, abs=1e-11)

        # Mixed permutation & continuous-scale invariants
        d_vars = rng.integers(0, 2, size=(1, n), dtype=np.int64)
        c_vars = x[:2] + 0.5 * d_vars
        for est in ("gaussian", "knn"):
            _, mh = mixed.shannon_entropy(d_vars, c_vars, continuous_estimator=est, k=3)
            _, mh_p = mixed.shannon_entropy(
                d_vars[:, perm], c_vars[:, perm], continuous_estimator=est, k=3
            )
            _, mh_s = mixed.shannon_entropy(
                d_vars, c_vars * scale, continuous_estimator=est, k=3
            )
            assert mh_p == pytest.approx(mh, abs=1e-11)
            assert mh_s == pytest.approx(
                mh + 2.0 * np.log(scale), rel=1e-10, abs=1e-10
            )
            _, mmi = mixed.mutual_information(
                d_vars, c_vars, continuous_estimator=est, k=3
            )
            _, mmi_s = mixed.mutual_information(
                d_vars, c_vars * scale, continuous_estimator=est, k=3
            )
            assert mmi_s == pytest.approx(mmi, rel=1e-10, abs=1e-10)


def test_lattice_mobius_exact_reconstruction_randomized():
    rng = np.random.default_rng(20261219)
    for n_inputs in (2, 3):
        base = lattices.load_lattice(n_inputs)
        atoms = list(base.nodes)
        for trial in range(min(TRIALS, 8)):
            # Scalar reconstruction including large dynamic range
            vals = {a: float(rng.uniform(-1e6, 1e6)) for a in atoms}
            if trial % 3 == 0:
                vals[atoms[0]] = 0.0
            inv = lattices.mobius_inversion(lambda atom, table=vals: table[atom], base, {})
            for a in atoms:
                downset = [a, *inv.nodes[a]["descendants"]]
                reconstructed = sum(inv.nodes[b]["pi"] for b in downset)
                assert reconstructed == pytest.approx(vals[a], rel=1e-12, abs=1e-9)

            # Vector reconstruction with mixed finite and +inf lanes
            arr_vals = {
                a: np.array([float(rng.uniform(-100.0, 100.0)), 0.0]) for a in atoms
            }
            top = next(a for a in atoms if base.nodes[a]["top"])
            arr_vals[top][1] = np.inf
            inv_arr = lattices.mobius_inversion(lambda atom, table=arr_vals: table[atom], base, {})
            assert inv_arr.nodes[top]["pi"][1] == np.inf
            for a in atoms:
                downset = [a, *inv_arr.nodes[a]["descendants"]]
                reconstructed = sum(inv_arr.nodes[b]["pi"][0] for b in downset)
                assert reconstructed == pytest.approx(
                    arr_vals[a][0], rel=1e-12, abs=1e-10
                )


def test_impact_markov_and_role_invariants():
    rng = np.random.default_rng(20261220)
    state_table = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.int64)
    lags = [0, 1, 2, 4, 8]
    for _ in range(min(TRIALS, 10)):
        # Construct a strictly positive reversible Markov chain
        raw = rng.uniform(0.1, 2.0, size=(4, 4))
        sym = raw + raw.T
        tmat = sym / sym.sum(axis=1, keepdims=True)
        pi = sym.sum(axis=1) / sym.sum()
        curves = impact.exact_markov_information_decay(
            tmat, state_table, initial_dist=pi, lags=lags, mode="node_to_system"
        )
        assert curves.shape == (2, len(lags))
        assert np.all(np.isfinite(curves))
        assert np.all(curves >= -1e-12)
        # Data-processing inequality on stationary Markov chains: I(S_i(0); S(t)) is non-increasing in t
        assert np.all(np.diff(curves, axis=1) <= 1e-11)
        # Upper bounded by marginal node entropy (<= 1 bit for binary node)
        assert np.all(curves <= 1.0 + 1e-11)

        # node_roles bounded in [-1, 1] and invariant under positive affine scaling
        imp = rng.uniform(0.0, 10.0, size=6)
        asym = rng.uniform(0.0, 5.0, size=6)
        roles = impact.node_roles(imp, asym)
        assert np.all((roles >= -1.0 - 1e-12) & (roles <= 1.0 + 1e-12))
        roles_scaled = impact.node_roles(3.5 * imp + 2.0, 0.25 * asym + 7.0)
        np.testing.assert_allclose(roles_scaled, roles, atol=1e-12)

        # pt_bayescount bounded in [1, K]
        probs = rng.dirichlet(np.ones(5))
        bc = impact.pt_bayescount(probs, nt=50)
        assert 1.0 - 1e-12 <= bc <= 5.0 + 1e-12


def test_welch_csd_and_spectral_rates_match_scipy_randomized():
    from scipy.signal import csd as scipy_csd

    rng = np.random.default_rng(20261221)
    for trial in range(min(TRIALS, 8)):
        d = int(rng.integers(2, 4))
        n_samples = 256
        nperseg = int(rng.choice([32, 64]))
        fs = float(rng.choice([1.0, 2.5, 50.0]))
        # Stationary correlated AR(1) multivariate process
        a = rng.uniform(-0.4, 0.4, size=(d, d)) / d
        eps = rng.standard_normal((d, n_samples))
        x = np.zeros_like(eps)
        for t in range(1, n_samples):
            x[:, t] = a @ x[:, t - 1] + eps[:, t]

        idxs = tuple(range(d))
        s_nw, _ = gaussian.construct_csd_tensor(idxs, x, fs=fs, nperseg=nperseg)
        s_ref = np.zeros_like(s_nw)
        for i in range(d):
            for j in range(d):
                _, pxy = scipy_csd(
                    x[i],
                    x[j],
                    fs=fs,
                    window="hann",
                    nperseg=nperseg,
                    noverlap=nperseg // 2,
                    detrend="constant",
                    return_onesided=False,
                    scaling="density",
                )
                s_ref[:, i, j] = np.fft.fftshift(pxy)
        np.testing.assert_allclose(s_nw, s_ref, rtol=1e-11, atol=1e-11)

        # Differential entropy rate matches 0.5 * (d * ln(2*pi*e) + ln det(fs * S(f)))
        h_bins, h_avg = gaussian.differential_entropy_rate(idxs, x, fs=fs, nperseg=nperseg)
        expected_bins = np.array(
            [
                0.5 * (d * np.log(2.0 * np.pi * np.e) + np.linalg.slogdet(fs * s_ref[f])[1])
                for f in range(nperseg)
            ]
        )
        np.testing.assert_allclose(h_bins, expected_bins, rtol=1e-10, atol=1e-10)
        assert h_avg == pytest.approx(float(np.mean(expected_bins)), rel=1e-10, abs=1e-10)


def test_mixed_gaussian_mixture_matches_scipy_logsumexp_randomized():
    from scipy.special import logsumexp
    from scipy.stats import multivariate_normal

    rng = np.random.default_rng(20261222)
    for _ in range(min(TRIALS, 8)):
        n = 90
        dc = 2
        d_vars = rng.integers(0, 3, size=(1, n), dtype=np.int64)
        c_vars = rng.standard_normal((dc, n))
        for k in range(3):
            mask = d_vars[0] == k
            c_vars[:, mask] = (k + 1) * 0.7 * c_vars[:, mask] + np.array([[k * 1.5], [-k * 0.8]])

        _, mi_nw = mixed.mutual_information(
            d_vars, c_vars, continuous_estimator="gaussian_mixture"
        )
        # Independent reference: H(C) via Gaussian mixture - sum_k p_k H(C|D=k)
        # Compute exact local log p(c) = logsumexp_k(log p_k + log N(c; mu_k, cov_k))
        log_comp = []
        h_cond = 0.0
        for k in range(3):
            mask = d_vars[0] == k
            pk = float(mask.mean())
            sub = c_vars[:, mask]
            mu = sub.mean(axis=1)
            cov = np.cov(sub, ddof=0)
            lp = multivariate_normal.logpdf(c_vars.T, mean=mu, cov=cov)
            log_comp.append(np.log(pk) + lp)
            h_cond += pk * float(-np.mean(multivariate_normal.logpdf(sub.T, mean=mu, cov=cov)))
        log_mix = logsumexp(np.vstack(log_comp), axis=0)
        h_mix = float(-np.mean(log_mix))
        assert mi_nw == pytest.approx(h_mix - h_cond, rel=1e-11, abs=1e-11)


def test_discrete_estimators_and_sample_entropy_extreme_scales_randomized():
    from nthwise.discrete import estimators as d_est

    rng = np.random.default_rng(20261223)
    for trial in range(min(TRIALS, 8)):
        n = 80
        data = rng.integers(0, 3, size=(3, n), dtype=np.int64)
        data[2] = (data[0] + data[1]) % 3
        p_mle = d_est.dirichlet_probabilities(data, "mle")
        p_emp = d_utils.construct_joint_distribution(data)
        assert set(p_mle.keys()) == set(p_emp.keys())
        for k, v in p_emp.items():
            assert p_mle[k] == pytest.approx(v, abs=1e-14)
        for est_fn in (
            d_est.miller_madow_entropy,
            d_est.grassberger_entropy,
            d_est.chao_shen_entropy,
            d_est.dirichlet_entropy,
        ):
            h = est_fn(data)
            assert np.isfinite(h) and h >= -1e-12
            tc = d_est.total_correlation((0, 1, 2), data, est_fn)
            dtc = d_est.dual_total_correlation((0, 1, 2), data, est_fn)
            o_inf = d_est.o_information((0, 1, 2), data, est_fn)
            assert o_inf == pytest.approx(tc - dtc, abs=1e-12)
        pt_mi = d_est.panzeri_treves_mutual_information((0,), (2,), data)
        assert np.isfinite(pt_mi)

        # Sample entropy scale invariance across 1e-150 .. 1e150
        ts = rng.standard_normal((1, 50))
        base_se = knn.sample_entropy((0,), ts, m=2, r=0.5, normalize_r=True)
        for exp in (-150, 150):
            s = float(10.0**exp)
            assert knn.sample_entropy((0,), ts * s, m=2, r=0.5, normalize_r=True) == pytest.approx(
                base_se, abs=1e-12
            )
