"""Exhaustive mathematical correctness, invariance, and edge-case tests across all nthwise modules.

Validates every method family against closed-form analytical solutions, conservation laws,
Monte Carlo vs exact Markov propagation, coupled VAR(1) spectral integrals, scale and
relabeling invariances, and degenerate constant/zero-probability edge cases.
"""

from __future__ import annotations

import numpy as np
import pytest
import nthwise as nw
import nthwise.discrete.estimators as disc_est
from nthwise.discrete.distributions import AND_DIST, GIANT_BIT, XOR_DIST
from scipy.integrate import trapezoid


# ---------------------------------------------------------------------------
# 1. Discrete: finite-sample estimators, 3/4-source PID, PhiID, alpha-synergy,
#    Lempel-Ziv, representational complexity, and zero-probability edge cases
# ---------------------------------------------------------------------------


def test_discrete_finite_sample_estimators_analytical_and_identities():
    rng = np.random.default_rng(101)
    # Exact Miller-Madow closed form on uniform 4-symbol array: H_MLE + (K-1)/(2N)
    x_unif = np.tile(np.arange(4), 1000)[None, :]
    h_true = np.log(4.0)
    assert abs(disc_est.miller_madow_entropy(x_unif) - (h_true + 3.0 / 8000.0)) < 1e-12
    assert abs(disc_est.grassberger_entropy(x_unif) - h_true) < 1e-3
    assert abs(disc_est.chao_shen_entropy(x_unif) - h_true) < 1e-3
    assert abs(disc_est.dirichlet_entropy(x_unif, alpha=0.5) - h_true) < 1e-3

    # XOR sample (20k) in nats across all four built-in entropy estimators
    n = 20_000
    b0 = rng.integers(0, 2, size=n)
    b1 = rng.integers(0, 2, size=n)
    bx = b0 ^ b1
    arr_xor = np.vstack([b0, b1, bx])
    arr_copy = np.vstack([b0, b0, b0])
    ln2 = np.log(2.0)

    for est_fn in (
        disc_est.miller_madow_entropy,
        disc_est.grassberger_entropy,
        disc_est.chao_shen_entropy,
        disc_est.dirichlet_entropy,
    ):
        mi = disc_est.mutual_information((0,), (1,), arr_copy, est_fn)
        cmi = disc_est.conditional_mutual_information((0,), (2,), (1,), arr_xor, est_fn)
        tc = disc_est.total_correlation((0, 1, 2), arr_xor, est_fn)
        dtc = disc_est.dual_total_correlation((0, 1, 2), arr_xor, est_fn)
        s = disc_est.s_information((0, 1, 2), arr_xor, est_fn)
        o = disc_est.o_information((0, 1, 2), arr_xor, est_fn)
        dk1 = disc_est.delta_k(1, (0, 1, 2), arr_xor, est_fn)
        assert abs(mi - ln2) < 0.01
        assert abs(cmi - ln2) < 0.01
        assert abs(tc - ln2) < 0.01
        assert abs(dtc - 2.0 * ln2) < 0.01
        assert abs(s - (tc + dtc)) < 1e-12
        assert abs(o - (tc - dtc)) < 1e-12
        assert abs(o - (-ln2)) < 0.01
        assert abs(dk1 - dtc) < 1e-12

    assert abs(disc_est.panzeri_treves_mutual_information((0,), (1,), arr_copy) - ln2) < 0.01

    p_plug = disc_est.plugin_probabilities(arr_xor)
    assert len(p_plug) == 4 and abs(sum(p_plug.values()) - 1.0) < 1e-14
    for prior in ("mle", "laplace", "jeffreys", "perks"):
        p_dir = disc_est.dirichlet_probabilities(arr_xor, prior=prior)
        assert abs(sum(p_dir.values()) - 1.0) < 1e-14


def test_discrete_higher_order_pid_phiid_alpha_lz_and_edge_cases():
    # 3-source (18 atoms) and 4-source (166 atoms) parity gates
    par4 = {(a, b, c, a ^ b ^ c): 1.0 / 8.0 for a in (0, 1) for b in (0, 1) for c in (0, 1)}
    for rf in ("mmi", "imin", "ipm", "isx"):
        _, p3 = nw.discrete.partial_information_decomposition((0, 1, 2), (3,), par4, rf)
        assert len(p3) == 18
        assert abs(sum(p3.values()) - 1.0) < 1e-12
        if rf in ("mmi", "imin", "ipm"):
            assert abs(p3[((0, 1, 2),)] - 1.0) < 1e-12

    par5 = {
        (a, b, c, d, a ^ b ^ c ^ d): 1.0 / 16.0
        for a in (0, 1)
        for b in (0, 1)
        for c in (0, 1)
        for d in (0, 1)
    }
    for rf in ("mmi", "imin"):
        _, p4 = nw.discrete.partial_information_decomposition((0, 1, 2, 3), (4,), par5, rf)
        assert len(p4) == 166
        assert abs(sum(p4.values()) - 1.0) < 1e-12
        assert abs(p4[((0, 1, 2, 3),)] - 1.0) < 1e-12

    # Discrete PhiID 16-atom exact conservation on 2-bit temporal copy
    dist_copy4 = {(a, b, a, b): 0.25 for a in (0, 1) for b in (0, 1)}
    for rf in ("mmi", "ipm", "isx"):
        _, phi = nw.discrete.integrated_information_decomposition((0, 1), (2, 3), dist_copy4, rf)
        assert len(phi) == 16
        assert abs(sum(phi.values()) - 2.0) < 1e-12

    # Discrete alpha-synergy telescoping identities across all 3 definitions
    prior_and = {(a, b, c): 1.0 / 8.0 for a in (0, 1) for b in (0, 1) for c in (0, 1)}
    h_and = nw.discrete.shannon_entropy(AND_DIST)[1]
    tc_and = nw.discrete.total_correlation(AND_DIST)[1]
    mi_and = nw.discrete.mutual_information((0, 1), (2,), AND_DIST)[1]
    kl_and = nw.discrete.kullback_leibler_divergence(AND_DIST, prior_and)[1]
    for defn in ("min", "max", "avg"):
        pes = nw.discrete.partial_entropy_spectra(AND_DIST, definition=defn)
        ptcs = nw.discrete.partial_total_correlation_spectra(AND_DIST, definition=defn)
        pis = nw.discrete.partial_information_spectra((0, 1), (2,), AND_DIST, definition=defn)
        pkls = nw.discrete.partial_kullback_leibler_spectra(AND_DIST, prior_and, definition=defn)
        assert abs(sum(p * sum(pes[s]) for s, p in AND_DIST.items()) - h_and) < 1e-12
        assert abs(sum(p * sum(ptcs[s]) for s, p in AND_DIST.items()) - tc_and) < 1e-12
        assert abs(sum(pis) - mi_and) < 1e-12
        assert abs(sum(p * sum(pkls[s]) for s, p in AND_DIST.items()) - kl_and) < 1e-12

    # Representational complexity bounds and exact canonical gate values
    _, pid_xor = nw.discrete.partial_information_decomposition((0, 1), (2,), XOR_DIST, "imin")
    _, pid_rdn = nw.discrete.partial_information_decomposition((0, 1), (2,), GIANT_BIT, "imin")
    assert abs(nw.discrete.representational_complexity(pid_xor) - 2.0) < 1e-12
    assert abs(nw.discrete.representational_complexity(pid_rdn) - 1.0) < 1e-12

    # Lempel-Ziv algebraic identities and synergy vs redundancy sign
    rng = np.random.default_rng(102)
    b0 = rng.integers(0, 2, size=8000)
    b1 = rng.integers(0, 2, size=8000)
    arr_copy = np.vstack([b0, b0, b0])
    arr_xor = np.vstack([b0, b1, b0 ^ b1])
    lz_tc = nw.discrete.lempel_ziv_total_correlation(arr_copy)
    lz_dtc = nw.discrete.lempel_ziv_dual_total_correlation(arr_copy)
    assert abs(nw.discrete.lempel_ziv_s_information(arr_copy) - (lz_tc + lz_dtc)) < 1e-12
    assert abs(nw.discrete.lempel_ziv_o_information(arr_copy) - (lz_tc - lz_dtc)) < 1e-12
    assert nw.discrete.lempel_ziv_o_information(arr_copy) > 0.5
    assert nw.discrete.lempel_ziv_o_information(arr_xor) < -0.3

    # Edge cases: zero-probability states and single-state deterministic distribution
    dist_zero = {**XOR_DIST, (0, 0, 1): 0.0, (1, 1, 1): 0.0}
    assert abs(nw.discrete.shannon_entropy(dist_zero)[1] - 2.0) < 1e-12
    assert abs(nw.discrete.o_information(dist_zero)[1] - (-1.0)) < 1e-12
    assert abs(nw.discrete.idep_partial_information_decomposition(((0,), (1,)), (2,), dist_zero)["syn"] - 1.0) < 1e-6
    single = {(0, 0): 1.0}
    assert nw.discrete.shannon_entropy(single)[1] == 0.0
    assert nw.discrete.total_correlation(single)[1] == 0.0
    assert nw.discrete.o_information(single)[1] == 0.0


# ---------------------------------------------------------------------------
# 2. Gaussian: local_* exact mean identities, non-zero-mean KL, Kay-Ince I_dep,
#    coupled VAR(1) CSD spectral integrals, SA & irreducible_synergy, scale inv
# ---------------------------------------------------------------------------


def test_gaussian_local_identities_nonzero_kl_idep_and_sa():
    rng = np.random.default_rng(201)
    n = 4000
    cov = np.array(
        [
            [1.0, 0.7, 0.4, 0.2],
            [0.7, 1.2, 0.5, 0.3],
            [0.4, 0.5, 0.9, 0.6],
            [0.2, 0.3, 0.6, 1.1],
        ]
    )
    X = rng.multivariate_normal(np.zeros(4), cov, size=n).T
    X -= X.mean(axis=1, keepdims=True)
    S = (X @ X.T) / n
    S_prior = np.eye(4) * 1.7

    # Every local_* average matches its analytical global value to machine precision
    assert abs(nw.gaussian.local_differential_entropy(X, cov=S).mean() - nw.gaussian.differential_entropy(S)) < 1e-12
    assert abs(nw.gaussian.local_conditional_entropy((0, 1), (2, 3), X, cov=S).mean() - nw.gaussian.conditional_entropy((0, 1), (2, 3), S)) < 1e-12
    assert abs(nw.gaussian.local_mutual_information((0, 1), (2, 3), X, cov=S).mean() - nw.gaussian.mutual_information((0, 1), (2, 3), S)) < 1e-12
    assert abs(nw.gaussian.local_conditional_mutual_information((0,), (3,), (1, 2), X, cov=S).mean() - nw.gaussian.conditional_mutual_information((0,), (3,), (1, 2), S)) < 1e-12
    assert abs(nw.gaussian.local_total_correlation(X, cov=S).mean() - nw.gaussian.total_correlation(S)) < 1e-12
    assert abs(nw.gaussian.local_dual_total_correlation(X, cov=S).mean() - nw.gaussian.dual_total_correlation(S)) < 1e-12
    assert abs(nw.gaussian.local_s_information(X, cov=S).mean() - nw.gaussian.s_information(S)) < 1e-12
    assert abs(nw.gaussian.local_o_information(X, cov=S).mean() - nw.gaussian.o_information(S)) < 1e-12
    assert abs(nw.gaussian.local_co_information(X, cov=S).mean() - nw.gaussian.co_information(S)) < 1e-12
    assert abs(nw.gaussian.local_description_complexity(X, cov=S).mean() - nw.gaussian.description_complexity(S)) < 1e-12
    assert abs(nw.gaussian.local_kullback_leibler_divergence(S, S_prior, X).mean() - nw.gaussian.kullback_leibler_divergence(S, S_prior)) < 1e-12

    # Non-zero mean multivariate Gaussian KL divergence
    m0 = np.array([1.2, -0.5])
    m1 = np.array([-0.3, 0.8])
    s0 = np.array([[1.0, 0.4], [0.4, 1.3]])
    s1 = np.array([[1.8, -0.2], [-0.2, 0.9]])
    dm = m1 - m0
    kl_exact = 0.5 * (
        np.trace(np.linalg.solve(s1, s0))
        + float(dm @ np.linalg.solve(s1, dm))
        - 2.0
        + np.log(np.linalg.det(s1) / np.linalg.det(s0))
    )
    assert abs(nw.gaussian.kullback_leibler_divergence(s0, s1, mu_posterior=m0, mu_prior=m1) - kl_exact) < 1e-12

    # Scale invariance of Gaussian MI, TC, O-info, Connected Info
    scale = np.diag([3.0, 0.25, 11.0, 0.5])
    S_scaled = scale @ S @ scale
    assert abs(nw.gaussian.mutual_information((0,), (1,), S) - nw.gaussian.mutual_information((0,), (1,), S_scaled)) < 1e-12
    assert abs(nw.gaussian.o_information(S) - nw.gaussian.o_information(S_scaled)) < 1e-12
    assert np.allclose(nw.gaussian.connected_information(S), nw.gaussian.connected_information(S_scaled), atol=1e-9)

    # Exact conservation across PID, PED, GID, PhiID, and Kay-Ince I_dep
    mi_01_2 = nw.gaussian.mutual_information((0, 1), (2,), S)
    assert abs(sum(nw.gaussian.partial_information_decomposition((0, 1), (2,), cov=S, redundancy_function="mmi").values()) - mi_01_2) < 1e-12
    assert abs(sum(nw.gaussian.partial_information_decomposition((0, 1), (2,), data=X, cov=S, redundancy_function="ipm")[1].values()) - mi_01_2) < 1e-12
    assert abs(sum(nw.gaussian.partial_entropy_decomposition(X, inputs=(0, 1, 2), cov=S)[1].values()) - nw.gaussian.differential_entropy(S, (0, 1, 2))) < 1e-12
    assert abs(sum(nw.gaussian.generalized_information_decomposition((0, 1, 2), X, S, S_prior)[1].values()) - nw.gaussian.kullback_leibler_divergence(S[:3, :3], S_prior[:3, :3])) < 1e-12
    mi_01_23 = nw.gaussian.mutual_information((0, 1), (2, 3), S)
    assert abs(sum(nw.gaussian.integrated_information_decomposition((0, 1), (2, 3), cov=S, redundancy_function="mmi").values()) - mi_01_23) < 1e-12
    assert abs(sum(nw.gaussian.integrated_information_decomposition((0, 1), (2, 3), data=X, cov=S, redundancy_function="ipm")[1].values()) - mi_01_23) < 1e-12

    for p, q, r in ((0.0, 0.7, 0.7), (0.7, 0.7, 0.7), (-0.2, 0.7, -0.7), (0.5, 0.8, 0.4)):
        cov_ki = np.array([[1.0, p, q], [p, 1.0, r], [q, r, 1.0]])
        res = nw.gaussian.idep_partial_information_decomposition(((0,), (1,)), (2,), cov_ki)
        assert abs(sum(res.values()) - nw.gaussian.mutual_information((0, 1), (2,), cov_ki)) < 1e-12
        assert abs(res["red"] + res["unq0"] - nw.gaussian.mutual_information((0,), (2,), cov_ki)) < 1e-12
        assert abs(res["red"] + res["unq1"] - nw.gaussian.mutual_information((1,), (2,), cov_ki)) < 1e-12
        assert all(v >= -1e-12 for v in res.values())

    # Simulated annealing & irreducible synergy on block-diagonal (synergistic + redundant) 6D Gaussian
    c_syn = np.array([[1.0, 0.0, 0.6], [0.0, 1.0, 0.6], [0.6, 0.6, 1.0]])
    c_red = np.array([[1.0, 0.85, 0.85], [0.85, 1.0, 0.85], [0.85, 0.85, 1.0]])
    cov6 = np.block([[c_syn, np.zeros((3, 3))], [np.zeros((3, 3)), c_red]])
    best_set, _, _ = nw.gaussian.simulated_annealing(cov6, nw.gaussian.neg_o_information, size=3, seed=0)
    assert best_set == {0, 1, 2}
    assert nw.gaussian.irreducible_synergy(cov6, (0, 1, 2)) is True

    # Degenerate zero-variance 1D local entropy returns -inf (never NaN)
    h_deg = nw.gaussian.local_differential_entropy(np.ones((1, 50)))
    assert not np.any(np.isnan(h_deg))


def test_gaussian_coupled_var1_csd_matches_exact_spectral_integral():
    A = np.array([[0.6, 0.25, 0.0], [0.0, 0.5, 0.3], [0.2, 0.0, 0.55]])
    Se = np.array([[1.0, 0.3, 0.1], [0.3, 1.0, 0.2], [0.1, 0.2, 1.0]])

    omegas = np.linspace(0.0, np.pi, 1001)
    tc_spec = np.zeros_like(omegas)
    h_spec = np.zeros_like(omegas)
    for idx, w in enumerate(omegas):
        H = np.linalg.inv(np.eye(3) - A * np.exp(-1j * w))
        Sw = H @ Se @ H.conj().T
        det_s = float(np.real(np.linalg.det(Sw)))
        prod_diag = float(np.prod(np.real(np.diag(Sw))))
        tc_spec[idx] = 0.5 * np.log(prod_diag / det_s)
        h_spec[idx] = 0.5 * np.log((2.0 * np.pi * np.e) ** 3 * det_s)
    tc_exact = float(trapezoid(tc_spec, omegas) / np.pi)
    h_exact = float(trapezoid(h_spec, omegas) / np.pi)
    # Given the previous state, only the innovation contributes entropy.
    h_noise = 0.5 * (3 * np.log(2 * np.pi * np.e) + np.linalg.slogdet(Se)[1])
    assert abs(h_exact - h_noise) < 1e-12

    rng = np.random.default_rng(202)
    T = 90_000
    eps = rng.multivariate_normal(np.zeros(3), Se, size=T)
    X = np.zeros((3, T))
    for t in range(1, T):
        X[:, t] = A @ X[:, t - 1] + eps[t]
    X = X[:, 4000:]

    _, h_est = nw.gaussian.differential_entropy_rate((0, 1, 2), X, nperseg=1024)
    _, tc_est = nw.gaussian.total_correlation_rate((0, 1, 2), X, nperseg=1024)
    _, dtc_est = nw.gaussian.dual_total_correlation_rate((0, 1, 2), X, nperseg=1024)
    _, s_est = nw.gaussian.s_information_rate((0, 1, 2), X, nperseg=1024)
    _, o_est = nw.gaussian.o_information_rate((0, 1, 2), X, nperseg=1024)
    _, kwms_est = nw.gaussian.k_wms_rate((0, 1, 2), 1, X, nperseg=1024)
    assert abs(h_est - h_exact) < 0.05
    assert abs(tc_est - tc_exact) < 0.04
    assert abs(s_est - (tc_est + dtc_est)) < 1e-12
    assert abs(o_est - (tc_est - dtc_est)) < 1e-12
    assert abs(kwms_est - dtc_est) < 1e-12
    assert np.allclose(nw.gaussian.fftfreqs_hz(1024, 100), np.fft.fftshift(np.fft.fftfreq(1024, d=0.01)), atol=1e-12)


# ---------------------------------------------------------------------------
# 3. KNN: KSG-1/KSG-2/Euclidean, shift+scale invariance, constant/NaN safety
# ---------------------------------------------------------------------------


def test_knn_algorithms_invariance_and_constant_sample_entropy():
    rng = np.random.default_rng(301)
    cov3 = np.array([[1.0, 0.7, 0.5], [0.7, 1.0, 0.7], [0.5, 0.7, 1.0]])
    X = rng.multivariate_normal(np.zeros(3), cov3, size=6000).T
    mi_true = nw.gaussian.mutual_information((0,), (1,), cov3)
    tc_true = nw.gaussian.total_correlation(cov3)

    _, mi1 = nw.knn.mutual_information_1((0,), (1,), k=5, data=X)
    _, mi2 = nw.knn.mutual_information_2((0,), (1,), k=5, data=X)
    _, mi_euc = nw.knn.mutual_information((0,), (1,), k=5, data=X, algorithm=1, p=2.0)
    _, tc1 = nw.knn.total_correlation_1(X, k=5)
    _, tc2 = nw.knn.total_correlation_2(X, k=5)
    assert abs(mi1 - mi_true) < 0.05
    assert abs(mi2 - mi_true) < 0.05
    assert abs(mi_euc - mi_true) < 0.05
    assert abs(tc1 - tc_true) < 0.07
    assert abs(tc2 - tc_true) < 0.07
    precomp = nw.knn.local_precompute_sources(X, k=5)
    assert len(precomp) == 7 and all(arr.shape[1] == X.shape[1] for arr in precomp.values())

    # Uniform scale + shift invariance
    X_sc = 7.5 * X + np.array([[100.0], [-50.0], [25.0]])
    assert abs(nw.knn.mutual_information((0,), (1,), 5, X_sc)[1] - mi1) < 1e-10
    assert abs(nw.knn.o_information(X_sc, 5)[1] - nw.knn.o_information(X, 5)[1]) < 1e-10

    # Sample entropy & cross-sample entropy (including constant-series NaN regression test!)
    t = np.linspace(0.0, 40.0 * np.pi, 1200)
    sine = np.sin(t)[None, :]
    noise = rng.standard_normal((1, 1200))
    assert nw.knn.sample_entropy((0,), sine, m=2, r=0.2) < 0.25
    assert nw.knn.sample_entropy((0,), noise, m=2, r=0.2) > 1.5

    # Cross-sample entropy symmetry: CSE(X, Y) == CSE(Y, X)
    xy = rng.standard_normal((2, 700))
    assert abs(nw.knn.cross_sample_entropy((0,), (1,), xy, m=2, r=0.3) - nw.knn.cross_sample_entropy((1,), (0,), xy, m=2, r=0.3)) < 1e-12

    # Constant series regression checks: const vs const == 0.0, const vs white noise ~ -ln(P(|Z|<=r)) (never 0 or NaN!)
    const = np.ones(1200)
    assert nw.knn.sample_entropy((0,), const[None, :], m=2, r=0.2) == 0.0
    assert nw.knn.cross_sample_entropy((0,), (1,), np.vstack([const, const]), m=2, r=0.2) == 0.0
    cse_const_noise = nw.knn.cross_sample_entropy((0,), (1,), np.vstack([const, rng.standard_normal(1200)]), m=2, r=0.5)
    # P(|N(0,1)| <= 0.5) = 0.3829 -> expected Cross-SampEn = -ln(0.3829) = 0.960 nats
    assert np.isfinite(cse_const_noise) and abs(cse_const_noise - (-np.log(0.3829249))) < 0.25


# ---------------------------------------------------------------------------
# 4. Neural: quantitative decompositions, AR(1) rate, and kwargs validation
# ---------------------------------------------------------------------------


def test_neural_quantitative_decompositions_rate_and_kwargs_validation():
    rng = np.random.default_rng(401)
    cov3 = np.array([[1.0, 0.7, 0.5], [0.7, 1.0, 0.7], [0.5, 0.7, 1.0]])
    X3 = rng.multivariate_normal(np.zeros(3), cov3, size=3000)
    prior3 = rng.standard_normal((3000, 3))
    fkw = {"num_layers": 2, "hidden_features": 24, "seed": 0}
    tkw = {"num_epochs": 45, "batch_size": 256, "lr": 0.01}

    h3_true = nw.gaussian.differential_entropy(cov3)
    mi_true = nw.gaussian.mutual_information((0, 1), (2,), cov3)
    kl_true = nw.gaussian.kullback_leibler_divergence(cov3, np.eye(3))

    _, h3_nn, flow = nw.neural.differential_entropy((0, 1, 2), X3, flow_kwargs=fkw, train_kwargs=tkw)
    assert isinstance(flow, nw.neural.NormalizingFlow)
    _, h3_eval = nw.neural.evaluate_flow(flow, X3)
    assert abs(h3_nn - h3_eval) < 1e-10
    assert abs(h3_nn - h3_true) < 0.12

    _, ped_nn = nw.neural.partial_entropy_decomposition(X3, flow_kwargs=fkw, train_kwargs=tkw)
    assert abs(sum(ped_nn.values()) - h3_nn) < 0.08

    pid_mmi = nw.neural.partial_information_decomposition((0, 1), (2,), X3, redundancy_function="mmi", flow_kwargs=fkw, train_kwargs=tkw)
    _, pid_ipm = nw.neural.partial_information_decomposition((0, 1), (2,), X3, redundancy_function="ipm", flow_kwargs=fkw, train_kwargs=tkw)
    assert abs(sum(pid_mmi.values()) - mi_true) < 0.14
    assert abs(sum(pid_ipm.values()) - mi_true) < 0.14

    _, gid_nn = nw.neural.generalized_information_decomposition((0, 1, 2), X3, prior3, flow_kwargs=fkw, train_kwargs=tkw)
    assert abs(sum(gid_nn.values()) - kl_true) < 0.18

    # AR(1) entropy rate matches exact 0.5 * ln(2*pi*e*sigma^2)
    T = 3500
    x_ar = np.zeros((T, 1))
    for t in range(1, T):
        x_ar[t, 0] = 0.8 * x_ar[t - 1, 0] + 0.6 * rng.standard_normal()
    _, hrate_nn, _ = nw.neural.differential_entropy_rate((0,), x_ar, lag=1, flow_kwargs=fkw, train_kwargs=tkw)
    assert abs(hrate_nn - 0.5 * np.log(2.0 * np.pi * np.e * 0.36)) < 0.12

    # Unknown keys in flow_kwargs / train_kwargs raise ValueError instead of silent ignore
    with pytest.raises(ValueError, match="Unknown flow_kwargs"):
        nw.neural.differential_entropy((0,), X3, flow_kwargs={"bogus_key": 1})
    with pytest.raises(ValueError, match="Unknown train_kwargs"):
        nw.neural.differential_entropy((0,), X3, train_kwargs={"bogus_key": 1})


# ---------------------------------------------------------------------------
# 5. Mixed: H(D|C) chain rule, PhiID conservation (mmi & ipm), neural parity
# ---------------------------------------------------------------------------


def test_mixed_conditional_continuous_and_phiid_conservation():
    rng = np.random.default_rng(501)
    n = 8000
    b = rng.integers(0, 2, size=(1, n))
    y = (2.0 * b[0] - 1.0 + rng.standard_normal(n))[None, :]

    _, h_joint = nw.mixed.shannon_entropy(b, y, continuous_estimator="knn", k=7)
    _, h_d_given_c = nw.mixed.conditional_entropy(b, y, conditional="continuous", continuous_estimator="knn", k=7)
    _, h_y = nw.knn.differential_entropy(y, k=7)
    _, mi_knn = nw.mixed.mutual_information(b, y, continuous_estimator="knn", k=7)
    assert abs(h_d_given_c - (h_joint - h_y)) < 0.04
    assert abs(h_d_given_c - (np.log(2.0) - mi_knn)) < 0.04
    assert h_d_given_c >= -0.02

    # Mixed PhiID conservation for both mmi and ipm
    b0 = rng.integers(0, 2, size=4000)
    b1 = rng.integers(0, 2, size=4000)
    c0 = 2.0 * b0 + 0.5 * rng.standard_normal(4000)
    c1 = 2.0 * b1 + 0.5 * rng.standard_normal(4000)
    D2 = np.vstack([b0, b1])
    C2 = np.vstack([c0, c1])
    _, mi_22 = nw.mixed.mutual_information(D2, C2, continuous_estimator="knn", k=5)
    phi_mmi = nw.mixed.integrated_information_decomposition((0, 1), (2, 3), D2, C2, redundancy_function="mmi", continuous_estimator="knn", k=5)
    _, phi_ipm = nw.mixed.integrated_information_decomposition((0, 1), (2, 3), D2, C2, redundancy_function="ipm", continuous_estimator="knn", k=5)
    assert len(phi_mmi) == 16 and abs(sum(phi_mmi.values()) - mi_22) < 1e-6
    assert len(phi_ipm) == 16 and abs(sum(phi_ipm.values()) - mi_22) < 1e-6


# ---------------------------------------------------------------------------
# 6. Impact & ePID: exact Markov vs MC parity, relabeling invariance, constants,
#    fit_information_decay batch parity, and direct ACIB embedding checks
# ---------------------------------------------------------------------------


def test_impact_markov_vs_monte_carlo_and_invariances():
    rng = np.random.default_rng(601)
    states = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.int64)
    P = np.zeros((4, 4))
    for i, (s0, s1) in enumerate(states):
        for j, (n0, n1) in enumerate(states):
            p0 = 0.80 if n0 == s0 else 0.20
            p1 = 0.85 if n1 == s0 else 0.15
            P[i, j] = p0 * p1

    T = 80_000
    cur = 0
    cdf = np.cumsum(P, axis=1)
    traj = np.zeros((2, T), dtype=np.int64)
    u = rng.random(T)
    for t in range(T):
        traj[:, t] = states[cur]
        cur = int(np.searchsorted(cdf[cur], u[t]))

    lags = list(range(1, 13))
    ex = nw.impact.exact_markov_information_impact(P, states, lags=lags)
    em = nw.discrete.information_impact(traj, lags=lags, mode="node_to_system")
    assert float(np.max(np.abs(ex["mi_curves"] - em["mi_curves"]))) < 0.015
    assert float(np.max(np.abs(ex["impact"] - em["impact"]))) < 0.05

    # State relabeling invariance & constant node safety
    relabelled = np.where(traj[:, :5000] == 0, -42, 99)
    imp_orig = nw.discrete.information_impact(traj[:, :5000], lags=range(1, 8))
    imp_rel = nw.discrete.information_impact(relabelled, lags=range(1, 8))
    assert np.allclose(imp_orig["mi_curves"], imp_rel["mi_curves"], atol=1e-14)

    with_const = np.vstack([traj[:, :3000], np.full(3000, 7, dtype=np.int64)])
    imp_c = nw.discrete.information_impact(with_const, lags=range(1, 8))
    assert np.all(np.isfinite(imp_c["impact"])) and abs(imp_c["impact"][2]) < 1e-12
    assert np.all(np.isfinite(imp_c["asymptotic"])) and abs(imp_c["asymptotic"][2]) < 1e-12

    # Parallel batch fitter matches single-curve fitter to machine precision
    lg = np.arange(1, 16, dtype=float)
    curves = np.vstack([0.6 * np.exp(-0.25 * lg) + 0.1, 0.3 * np.exp(-0.5 * lg) + 0.4])
    batch = nw.impact.fit_information_decay(curves, lags=lg)
    r0 = nw.impact.fit_decay_curve(lg, curves[0])
    r1 = nw.impact.fit_decay_curve(lg, curves[1])
    assert abs(batch["impact"][0] - r0["impact"]) < 1e-12
    assert abs(batch["asymptotic"][1] - r1["asymptotic"]) < 1e-12


def test_epid_acib_invariance_constants_and_independent_null():
    rng = np.random.default_rng(701)
    n = 4000
    x0 = rng.integers(0, 2, size=n)
    x1 = rng.integers(0, 2, size=n)
    x2 = x0 ^ x1
    noise = rng.integers(0, 2, size=n)
    arr = np.vstack([x0, x1, x2, noise])

    # Direct ACIB embedding check
    emb = nw.epid.acib_embedding(x0, x2, np.vstack([x1, noise]), k_max=8, k_min=2, loss_tol=0.05)
    assert emb["relative_cmi_loss"] <= 0.05 + 1e-9
    assert emb["cmi_embedded"] > 0.95
    assert emb["k_realized"] >= 2

    # State relabeling invariance (exact on XOR triad; noise-edge tie-breaks within 1e-4 bits)
    arr_rel = np.where(arr == 0, 17, -99)
    ep1 = nw.epid.epid_network(arr, redundancy="mmi")
    ep2 = nw.epid.epid_network(arr_rel, redundancy="mmi")
    assert np.allclose(ep1["synergistic"][:3, :3], ep2["synergistic"][:3, :3], atol=1e-12)
    assert np.allclose(ep1["synergistic"], ep2["synergistic"], atol=1e-4)
    assert np.allclose(ep1["redundant"], ep2["redundant"], atol=1e-4)

    # Constant node produces finite zeros (never NaN)
    ep_const = nw.epid.epid_network(np.vstack([arr[:, :2000], np.full(2000, 3, dtype=np.int64)]), redundancy="mmi")
    assert np.all(np.isfinite(ep_const["synergistic"])) and np.all(np.isfinite(ep_const["ncmi"]))
    assert np.allclose(ep_const["synergistic"][4, :], 0.0, atol=1e-12)
    assert np.allclose(ep_const["redundant"][4, :], 0.0, atol=1e-12)

    # Independent 4-variable null across all 6 redundancy functions
    ind4 = rng.integers(0, 2, size=(4, 4000))
    for rf in ("mmi", "imin", "irr", "ipm", "isx", "idep"):
        net_ind = nw.epid.epid_network(ind4, redundancy=rf)
        for k in ("redundant", "unique_source", "unique_remainder", "synergistic"):
            assert np.all(np.isfinite(net_ind[k]))
            assert float(np.max(np.abs(net_ind[k]))) < 0.02

    # Clean ValueError for p < 3
    with pytest.raises(ValueError):
        nw.epid.epid_network(np.vstack([x0, x1]))
