"""
Ground-truth analytical expectation tests across all 5 estimators
(discrete, gaussian, knn, neural, mixed), validating closed-form identities,
axioms, textbook gates, and exact information-theoretic laws.
"""

import numpy as np
import pytest
from scipy.special import roots_hermite
import nthwise as jt
from nthwise.discrete.distributions import AND_DIST, XOR_DIST, GIANT_BIT as RDN_DIST, TWO_BIT_COPY as COPY_DIST

UNQ_DIST = {(0, 0, 0): 0.25, (0, 1, 0): 0.25, (1, 0, 1): 0.25, (1, 1, 1): 0.25}


# ---------------------------------------------------------------------------
# 1. Discrete: Exact closed-form expectations & axioms (bits)
# ---------------------------------------------------------------------------


def test_discrete_exact_canonical_gates():
    # XOR: X0, X1 indep fair bits, X2 = X0 ^ X1
    # H(X0,X1,X2) = 2, TC = 1, DTC = 2, O = TC - DTC = -1, S = TC + DTC = 3, Co = -1
    assert abs(jt.discrete.shannon_entropy(XOR_DIST)[1] - 2.0) < 1e-14
    assert abs(jt.discrete.total_correlation(XOR_DIST)[1] - 1.0) < 1e-14
    assert abs(jt.discrete.dual_total_correlation(XOR_DIST)[1] - 2.0) < 1e-14
    assert abs(jt.discrete.o_information(XOR_DIST)[1] - (-1.0)) < 1e-14
    assert abs(jt.discrete.s_information(XOR_DIST)[1] - 3.0) < 1e-14
    assert abs(jt.discrete.co_information(XOR_DIST)[1] - (-1.0)) < 1e-14

    # RDN (3-bit giant bit): X0 = X1 = X2 ~ Bern(0.5)
    # H = 1, TC = 2, DTC = 1, O = +1, S = 3, Co = +1
    assert abs(jt.discrete.shannon_entropy(RDN_DIST)[1] - 1.0) < 1e-14
    assert abs(jt.discrete.total_correlation(RDN_DIST)[1] - 2.0) < 1e-14
    assert abs(jt.discrete.dual_total_correlation(RDN_DIST)[1] - 1.0) < 1e-14
    assert abs(jt.discrete.o_information(RDN_DIST)[1] - 1.0) < 1e-14
    assert abs(jt.discrete.s_information(RDN_DIST)[1] - 3.0) < 1e-14
    assert abs(jt.discrete.co_information(RDN_DIST)[1] - 1.0) < 1e-14

    # Non-negative PIDs (mmi, imin) on XOR, RDN, UNQ
    for rf in ("mmi", "imin"):
        _, pid_xor = jt.discrete.partial_information_decomposition((0, 1), (2,), XOR_DIST, rf)
        assert abs(sum(pid_xor.values()) - 1.0) < 1e-12
        assert abs(pid_xor[((0, 1),)] - 1.0) < 1e-12
        assert abs(pid_xor[((0,), (1,))]) < 1e-12

        _, pid_rdn = jt.discrete.partial_information_decomposition((0, 1), (2,), RDN_DIST, rf)
        assert abs(sum(pid_rdn.values()) - 1.0) < 1e-12
        assert abs(pid_rdn[((0,), (1,))] - 1.0) < 1e-12
        assert abs(pid_rdn[((0, 1),)]) < 1e-12

        _, pid_unq = jt.discrete.partial_information_decomposition((0, 1), (2,), UNQ_DIST, rf)
        assert abs(sum(pid_unq.values()) - 1.0) < 1e-12
        assert abs(pid_unq[((0,),)] - 1.0) < 1e-12
        assert abs(pid_unq[((0,), (1,))]) < 1e-12

    # Signed pointwise PIDs (ipm, isx) conserve total MI on all gates
    for rf in ("ipm", "isx"):
        for gate in (XOR_DIST, RDN_DIST, UNQ_DIST):
            _, pid_g = jt.discrete.partial_information_decomposition((0, 1), (2,), gate, rf)
            assert abs(sum(pid_g.values()) - 1.0) < 1e-12

    # Makkeh et al. (2021) exact I_sx analytical values on XOR and UNQ
    log2_4_3 = np.log2(4.0 / 3.0)
    log2_3_2 = np.log2(3.0 / 2.0)
    _, pid_xor_isx = jt.discrete.partial_information_decomposition((0, 1), (2,), XOR_DIST, "isx")
    assert abs(pid_xor_isx[((0, 1),)] - log2_4_3) < 1e-12
    assert abs(pid_xor_isx[((0,), (1,))] - (-log2_3_2)) < 1e-12
    assert abs(pid_xor_isx[((0,),)] - log2_3_2) < 1e-12
    assert abs(pid_xor_isx[((1,),)] - log2_3_2) < 1e-12

    _, pid_unq_isx = jt.discrete.partial_information_decomposition((0, 1), (2,), UNQ_DIST, "isx")
    assert abs(pid_unq_isx[((0,), (1,))] - log2_4_3) < 1e-12
    assert abs(pid_unq_isx[((0,),)] - (1.0 - log2_4_3)) < 1e-12
    assert abs(pid_unq_isx[((1,),)] - (-log2_4_3)) < 1e-12
    assert abs(pid_unq_isx[((0, 1),)] - log2_4_3) < 1e-12

    # Two-bit COPY gate: classic PID benchmark contrasting I_min vs I_dep
    # I_min (Williams & Beer 2010): red = 1, syn = 1, unq0 = unq1 = 0 (known failure of identity axiom)
    _, pid_copy_imin = jt.discrete.partial_information_decomposition((0, 1), (2,), COPY_DIST, "imin")
    assert abs(pid_copy_imin[((0,), (1,))] - 1.0) < 1e-12
    assert abs(pid_copy_imin[((0, 1),)] - 1.0) < 1e-12
    assert abs(pid_copy_imin[((0,),)]) < 1e-12
    assert abs(pid_copy_imin[((1,),)]) < 1e-12

    # I_dep (James et al. 2018): satisfies identity axiom -> unq0 = unq1 = 1, red = syn = 0
    idep_copy = jt.discrete.idep_partial_information_decomposition(((0,), (1,)), (2,), COPY_DIST)
    assert abs(idep_copy["unq0"] - 1.0) < 1e-10
    assert abs(idep_copy["unq1"] - 1.0) < 1e-10
    assert abs(idep_copy["red"]) < 1e-10
    assert abs(idep_copy["syn"]) < 1e-10

    # AND gate exact values:
    # I_min (Williams & Beer 2010): red = 0.3112781245, unq0 = unq1 = 0, syn = 0.5
    _, pid_and_imin = jt.discrete.partial_information_decomposition((0, 1), (2,), AND_DIST, "imin")
    h_and = -(0.75 * np.log2(0.75) + 0.25 * np.log2(0.25))  # 0.8112781244591328
    assert abs(pid_and_imin[((0,), (1,))] - (h_and - 0.5)) < 1e-12
    assert abs(pid_and_imin[((0, 1),)] - 0.5) < 1e-12
    assert abs(pid_and_imin[((0,),)]) < 1e-12
    assert abs(pid_and_imin[((1,),)]) < 1e-12

    # I_dep (James, Emenheiser & Crutchfield 2018): red=0.0817, unq0=unq1=0.2296, syn=0.2704
    idep_and = jt.discrete.idep_partial_information_decomposition(((0,), (1,)), (2,), AND_DIST)
    assert abs(idep_and["red"] - 0.0817041659) < 1e-4
    assert abs(idep_and["unq0"] - 0.2295739585) < 1e-4
    assert abs(idep_and["unq1"] - 0.2295739585) < 1e-4
    assert abs(idep_and["syn"] - 0.2704260415) < 1e-4
    assert abs(sum(idep_and.values()) - h_and) < 1e-10


def test_discrete_exact_chain_rules_and_conservation_laws():
    # Asymmetric 3-variable non-trivial joint distribution
    rng = np.random.default_rng(123)
    raw = rng.dirichlet(np.ones(8))
    dist = {(a, b, c): float(raw[4 * a + 2 * b + c]) for a in (0, 1) for b in (0, 1) for c in (0, 1)}

    # Entropy chain rule: H(0,1,2) == H(0) + H(1|0) + H(2|0,1)
    h012 = jt.discrete.shannon_entropy(dist)[1]
    m0 = jt.discrete.utils.get_marginal_distribution((0,), dist)
    h0 = jt.discrete.shannon_entropy(m0)[1]
    h1_g0 = jt.discrete.conditional_entropy((1,), (0,), dist)[1]
    h2_g01 = jt.discrete.conditional_entropy((2,), (0, 1), dist)[1]
    assert abs(h012 - (h0 + h1_g0 + h2_g01)) < 1e-13

    # MI chain rule: I(0; 1,2) == I(0; 1) + I(0; 2 | 1)
    mi_0_12 = jt.discrete.mutual_information((0,), (1, 2), dist)[1]
    mi_0_1 = jt.discrete.mutual_information((0,), (1,), dist)[1]
    cmi_0_2_g1 = jt.discrete.conditional_mutual_information((0,), (2,), (1,), dist)[1]
    assert abs(mi_0_12 - (mi_0_1 + cmi_0_2_g1)) < 1e-13

    # Rosas identities: O = TC - DTC, S = TC + DTC
    tc = jt.discrete.total_correlation(dist)[1]
    dtc = jt.discrete.dual_total_correlation(dist)[1]
    o = jt.discrete.o_information(dist)[1]
    s = jt.discrete.s_information(dist)[1]
    assert abs(o - (tc - dtc)) < 1e-13
    assert abs(s - (tc + dtc)) < 1e-13

    # PED conservation: sum of atoms == H(0,1,2)
    for rf in ("hmin", "hsx"):
        _, ped = jt.discrete.partial_entropy_decomposition(dist, rf)
        assert abs(sum(ped.values()) - h012) < 1e-12

    # GID conservation: sum of atoms == D_KL(P || Q)
    prior = {k: 1.0 / 8.0 for k in dist}
    kl_pq = jt.discrete.kullback_leibler_divergence(dist, prior)[1]
    assert kl_pq >= 0.0
    for rf in ("hmin", "hsx"):
        _, gid = jt.discrete.generalized_information_decomposition(dist, prior, rf)
        assert abs(sum(gid.values()) - kl_pq) < 1e-12

    # Connected information conservation: sum_k CI(k) == TC
    ci = jt.discrete.connected_information(dist)
    assert abs(sum(ci) - tc) < 1e-7


# ---------------------------------------------------------------------------
# 2. Gaussian: Exact closed-form formulas (nats)
# ---------------------------------------------------------------------------


def test_gaussian_exact_closed_form_identities():
    # Equicorrelated n-variate Gaussian: Sigma_ii = 1, Sigma_ij = rho (i != j)
    # Eigenvalues: (1 + (n-1)*rho) once, (1 - rho) with multiplicity (n-1)
    n, rho = 5, 0.5
    cov = np.full((n, n), rho)
    np.fill_diagonal(cov, 1.0)

    logdet_full = np.log(1.0 + (n - 1) * rho) + (n - 1) * np.log(1.0 - rho)
    h_exact = 0.5 * (n * np.log(2.0 * np.pi * np.e) + logdet_full)
    tc_exact = -0.5 * logdet_full  # since marginal variances = 1

    # Conditional variance of X_i given X_{-i} by Schur complement:
    # det(Sigma_n) / det(Sigma_{n-1})
    logdet_nm1 = np.log(1.0 + (n - 2) * rho) + (n - 2) * np.log(1.0 - rho)
    h_cond_each = 0.5 * (np.log(2.0 * np.pi * np.e) + (logdet_full - logdet_nm1))
    dtc_exact = h_exact - n * h_cond_each
    o_exact = tc_exact - dtc_exact
    s_exact = tc_exact + dtc_exact

    assert abs(jt.gaussian.differential_entropy(cov) - h_exact) < 1e-12
    assert abs(jt.gaussian.total_correlation(cov) - tc_exact) < 1e-12
    assert abs(jt.gaussian.dual_total_correlation(cov) - dtc_exact) < 1e-12
    assert abs(jt.gaussian.o_information(cov) - o_exact) < 1e-12
    assert abs(jt.gaussian.s_information(cov) - s_exact) < 1e-12

    # Exact bivariate MI: -0.5 * ln(1 - rho^2)
    mi_exact = -0.5 * np.log(1.0 - rho**2)
    assert abs(jt.gaussian.mutual_information((0,), (1,), cov) - mi_exact) < 1e-12

    # Exact Markov chain X0 - X1 - X2: X0 _|_ X2 | X1 => CMI = 0 and 3rd-order connected info = 0!
    r = 0.7
    cov_markov = np.array([[1.0, r, r**2], [r, 1.0, r], [r**2, r, 1.0]])
    assert abs(jt.gaussian.conditional_mutual_information((0,), (2,), (1,), cov_markov)) < 1e-12
    ci_m = jt.gaussian.connected_information(cov_markov)
    # ci_m is ordered [CI(order=2), CI(order=3)] -> 3rd-order interaction is 0 for Markov chain
    assert abs(ci_m[-1]) < 1e-10
    assert abs(sum(ci_m) - jt.gaussian.total_correlation(cov_markov)) < 1e-10

    # Exact KL divergence between two multivariate Gaussians:
    # KL(N(0, S0) || N(0, S1)) = 0.5 * (tr(S1^{-1} S0) - d + ln(|S1| / |S0|))
    s0 = np.array([[1.0, 0.5], [0.5, 1.0]])
    s1 = np.array([[2.0, 0.2], [0.2, 1.5]])
    kl_exact = 0.5 * (
        np.trace(np.linalg.solve(s1, s0)) - 2.0 + np.log(np.linalg.det(s1) / np.linalg.det(s0))
    )
    assert abs(jt.gaussian.kullback_leibler_divergence(s0, s1) - kl_exact) < 1e-12

    # Exact Gaussian AR(1) entropy rate: h_inf = 0.5 * ln(2*pi*e * sigma_eps^2)
    rng = np.random.default_rng(3)
    a = 0.8
    sigma_e = 0.6
    t_len = 50_000
    x = np.zeros((1, t_len))
    eps = rng.standard_normal(t_len) * sigma_e
    for t in range(1, t_len):
        x[0, t] = a * x[0, t - 1] + eps[t]
    h_rate_exact = 0.5 * np.log(2.0 * np.pi * np.e * sigma_e**2)
    _, h_rate_est = jt.gaussian.differential_entropy_rate((0,), x, nperseg=1024)
    assert abs(h_rate_est - h_rate_exact) < 0.04


# ---------------------------------------------------------------------------
# 3. KNN: Convergence to exact analytical formulas & algebraic identities
# ---------------------------------------------------------------------------


def test_knn_analytical_convergence_and_identities():
    rng = np.random.default_rng(17)
    n = 10_000
    rho = 0.75
    cov = np.array([[1.0, rho, rho**2], [rho, 1.0, rho], [rho**2, rho, 1.0]])
    data = rng.multivariate_normal(np.zeros(3), cov, size=n).T

    # 1D Gaussian differential entropy: 0.5 * ln(2*pi*e) = 1.4189385 nats
    h1_exact = 0.5 * np.log(2.0 * np.pi * np.e)
    _, h1_knn = jt.knn.differential_entropy(data[0:1], k=5)
    assert abs(h1_knn - h1_exact) < 0.04

    # Bivariate MI vs exact -0.5 * ln(1 - rho^2)
    mi_exact = -0.5 * np.log(1.0 - rho**2)
    _, mi_knn = jt.knn.mutual_information((0,), (1,), 5, data)
    assert abs(mi_knn - mi_exact) < 0.05

    # Exact algebraic identity: 2-var Co-information == KSG-1 MI to machine precision!
    _, co2 = jt.knn.co_information(data[:2], k=5)
    assert abs(co2 - mi_knn) < 1e-13

    # Exact algebraic identity: 3-var Co-information == KSG O-information to machine precision!
    _, co3 = jt.knn.co_information(data, k=5)
    _, o3 = jt.knn.o_information(data, k=5)
    assert abs(co3 - o3) < 1e-13

    # Markov chain CMI I(X0; X2 | X1) == 0
    _, cmi_knn = jt.knn.conditional_mutual_information((0,), (2,), (1,), 7, data)
    assert abs(cmi_knn) < 0.04

    # GID exact conservation: sum of atoms == WKV KL divergence!
    q_data = rng.standard_normal((2, 3_000))
    p_data = data[:2, :3_000]
    _, kl_knn = jt.knn.kullback_leibler_divergence(p_data, q_data, k=5)
    _, gid_knn = jt.knn.generalized_information_decomposition((0, 1), p_data, q_data, k=5)
    assert abs(sum(gid_knn.values()) - kl_knn) < 1e-12


# ---------------------------------------------------------------------------
# 4. Mixed: Exact Gaussian-mixture analytical MI & higher-order gates
# ---------------------------------------------------------------------------


def _exact_binary_gaussian_mixture_mi_nats(mu: float, sigma: float) -> float:
    """Exact MI I(B; Y) in nats for B ~ Bern(0.5), Y | B=b ~ N((2b-1)*mu, sigma^2)
    via Gauss-Hermite quadrature.
    """
    # h(Y|B) = 0.5 * ln(2*pi*e*sigma^2)
    # h(Y) = -E_{Z~N(0,1)}[ ln( 0.5*N(mu+sigma*Z; mu, sigma^2) + 0.5*N(mu+sigma*Z; -mu, sigma^2) ) ]
    # Simplifies to I(B; Y) = ln(2) - E_{Z~N(0,1)}[ ln(1 + exp(-2*mu*(mu + sigma*Z)/sigma^2)) ]
    xs, ws = roots_hermite(64)
    z = np.sqrt(2.0) * xs
    weights = ws / np.sqrt(np.pi)
    expo = -2.0 * mu * (mu + sigma * z) / (sigma**2)
    # log(1 + exp(expo)) stably via logaddexp
    expect = np.sum(weights * np.logaddexp(0.0, expo))
    return float(np.log(2.0) - expect)


def test_mixed_analytical_gaussian_mixture_and_synergy():
    rng = np.random.default_rng(29)
    n = 15_000
    mu, sigma = 1.2, 1.0
    b = rng.integers(0, 2, size=n, dtype=np.int64)
    y = (2 * b - 1) * mu + sigma * rng.standard_normal(n)

    mi_exact = _exact_binary_gaussian_mixture_mi_nats(mu, sigma)
    _, mi_gauss = jt.mixed.mutual_information(b[None, :], y[None, :], continuous_estimator="gaussian")
    _, mi_knn = jt.mixed.mutual_information(b[None, :], y[None, :], continuous_estimator="knn", k=7)

    # Note: mixed Gaussian treats marginal p(Y) as a single Gaussian (upper bound on bimodal mixture),
    # whereas non-parametric KNN converges directly to the exact bimodal mixture MI!
    assert abs(mi_knn - mi_exact) < 0.03
    assert mi_gauss >= mi_exact - 0.02

    # Exact mixed chain rule: H(B, Y) = H(B) + H(Y | B)
    _, h_joint = jt.mixed.shannon_entropy(b[None, :], y[None, :], continuous_estimator="gaussian")
    _, h_cond = jt.mixed.conditional_entropy(
        b[None, :], y[None, :], conditional="discrete", continuous_estimator="gaussian"
    )
    h_b_nats = np.log(2.0)
    assert abs(h_joint - (h_b_nats + h_cond)) < 0.01

    # Mixed XOR synergy: B0, B1 indep fair bits, Y = 3*(B0 ^ B1) + 0.4*eps -> strongly negative O-info!
    b0 = rng.integers(0, 2, size=6_000, dtype=np.int64)
    b1 = rng.integers(0, 2, size=6_000, dtype=np.int64)
    y_xor = (3.0 * (b0 ^ b1) + 0.4 * rng.standard_normal(6_000))[None, :]
    _, o_xor = jt.mixed.o_information(np.vstack([b0, b1]), y_xor, continuous_estimator="knn", k=7)
    assert o_xor < -0.45

    # Mixed redundant giant bit: B0 = B1 = B, Y = 3*B + 0.4*eps -> strongly positive O-info!
    b_rdn = rng.integers(0, 2, size=6_000, dtype=np.int64)
    y_rdn = (3.0 * b_rdn + 0.4 * rng.standard_normal(6_000))[None, :]
    _, o_rdn = jt.mixed.o_information(
        np.vstack([b_rdn, b_rdn]), y_rdn, continuous_estimator="knn", k=7
    )
    assert o_rdn > 0.45


# ---------------------------------------------------------------------------
# 5. Neural: Normalizing-flow convergence to exact Gaussian entropy & MI
# ---------------------------------------------------------------------------


def test_neural_analytical_gaussian_entropy_and_mi():
    rng = np.random.default_rng(73)
    rho = 0.8
    cov = np.array([[1.0, rho], [rho, 1.0]])
    # Neural convention: (n_samples, n_features)
    data = rng.multivariate_normal(np.zeros(2), cov, size=4_000)

    h_exact = jt.gaussian.differential_entropy(cov)
    mi_exact = -0.5 * np.log(1.0 - rho**2)

    flow_kw = {"num_layers": 3, "hidden_features": 24, "seed": 0}
    train_kw = {"num_epochs": 80, "batch_size": 256, "lr": 0.01}

    _, h_neural, _ = jt.neural.differential_entropy((0, 1), data, flow_kwargs=flow_kw, train_kwargs=train_kw)
    _, mi_neural = jt.neural.mutual_information(
        (0,), (1,), data, flow_kwargs=flow_kw, train_kwargs=train_kw
    )

    assert abs(h_neural - h_exact) < 0.12
    assert abs(mi_neural - mi_exact) < 0.12

    # Independent Gaussians -> MI close to 0
    indep = rng.standard_normal((2_500, 2))
    _, mi_indep = jt.neural.mutual_information(
        (0,), (1,), indep, flow_kwargs=flow_kw, train_kwargs=train_kw
    )
    assert abs(mi_indep) < 0.08
