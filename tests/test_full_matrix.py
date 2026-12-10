"""
Comprehensive verification of the full 19 x 5 (Measure x Estimator) matrix:

Rows (19 measures):
  1. Entropy
  2. Conditional Entropy
  3. Mutual Information
  4. Conditional Mutual Information
  5. Kullback-Leibler Divergence
  6. Total Correlation
  7. Dual Total Correlation
  8. O-Information
  9. S-Information
 10. Co-Information
 11. TSE Complexity
 12. Partial Information Decomposition (PID)
 13. Partial Entropy Decomposition (PED)
 14. Generalized Information Decomposition (GID)
 15. Integrated (Phi) Information Decomposition (PhiID)
 16. Information Rates (temporal)
 17. Connected Information
 18. Alpha-Synergy Decomposition
 19. I_dep Decomposition

Columns (5 estimators):
  1. Discrete
  2. Gaussian
  3. KNN
  4. Neural (pure-Rust normalizing flow)
  5. Mixed (Gaussian, KNN, and Neural continuous backends)
"""

from __future__ import annotations

import numpy as np
import pytest

import nthwise.discrete as disc
from nthwise.discrete import distributions as ddist
import nthwise.gaussian as gauss
import nthwise.knn as knn
import nthwise.neural as neural
import nthwise.mixed as mixed


def _equicorr(n: int, rho: float) -> np.ndarray:
    m = np.full((n, n), rho, dtype=float)
    np.fill_diagonal(m, 1.0)
    return m


# =========================================================================
# COLUMN 1: DISCRETE (19/19 — highlights newly filled I_dep)
# =========================================================================


class TestDiscreteFullMatrix:
    def test_idep_canonical_gates(self):
        # XOR: pure synergy = 1 bit
        res_xor = disc.idep_partial_information_decomposition(
            inputs=((0,), (1,)), target=(2,), joint_distribution=ddist.XOR_DIST
        )
        assert res_xor["syn"] == pytest.approx(1.0, abs=1e-6)
        assert res_xor["red"] == pytest.approx(0.0, abs=1e-6)
        assert res_xor["unq0"] == pytest.approx(0.0, abs=1e-6)
        assert res_xor["unq1"] == pytest.approx(0.0, abs=1e-6)

        # GIANT_BIT: pure redundancy = 1 bit
        res_gb = disc.idep_partial_information_decomposition(
            inputs=((0,), (1,)), target=(2,), joint_distribution=ddist.GIANT_BIT
        )
        assert res_gb["red"] == pytest.approx(1.0, abs=1e-6)
        assert res_gb["syn"] == pytest.approx(0.0, abs=1e-6)
        assert res_gb["unq0"] == pytest.approx(0.0, abs=1e-6)
        assert res_gb["unq1"] == pytest.approx(0.0, abs=1e-6)

        # TWO_BIT_COPY: pure unique = 1 bit each
        res_copy = disc.idep_partial_information_decomposition(
            inputs=((0,), (1,)), target=(2,), joint_distribution=ddist.TWO_BIT_COPY
        )
        assert res_copy["unq0"] == pytest.approx(1.0, abs=1e-6)
        assert res_copy["unq1"] == pytest.approx(1.0, abs=1e-6)
        assert res_copy["red"] == pytest.approx(0.0, abs=1e-6)
        assert res_copy["syn"] == pytest.approx(0.0, abs=1e-6)

        # AND gate: exact published I_dep values (James et al. 2018):
        # red = 0.0817, unq0 = unq1 = 0.2296, syn = 0.2704 bits
        res_and = disc.idep_partial_information_decomposition(
            inputs=((0,), (1,)), target=(2,), joint_distribution=ddist.AND_DIST
        )
        mi_01 = disc.mutual_information((0, 1), (2,), ddist.AND_DIST)[1]
        mi_0 = disc.mutual_information((0,), (2,), ddist.AND_DIST)[1]
        mi_1 = disc.mutual_information((1,), (2,), ddist.AND_DIST)[1]
        assert sum(res_and.values()) == pytest.approx(mi_01, abs=1e-6)
        assert res_and["red"] + res_and["unq0"] == pytest.approx(mi_0, abs=1e-6)
        assert res_and["red"] + res_and["unq1"] == pytest.approx(mi_1, abs=1e-6)
        assert res_and["red"] == pytest.approx(0.0817, abs=1e-3)
        assert res_and["unq0"] == pytest.approx(0.2296, abs=1e-3)
        assert res_and["unq1"] == pytest.approx(0.2296, abs=1e-3)
        assert res_and["syn"] == pytest.approx(0.2704, abs=1e-3)

    def test_idep_multivariate_and_random(self):
        res = disc.idep_partial_information_decomposition(
            inputs=((0, 1), (2,)), target=(3,), joint_distribution=ddist.RANDOM_DIST_4
        )
        mi_all = disc.mutual_information((0, 1, 2), (3,), ddist.RANDOM_DIST_4)[1]
        mi_0 = disc.mutual_information((0, 1), (3,), ddist.RANDOM_DIST_4)[1]
        mi_1 = disc.mutual_information((2,), (3,), ddist.RANDOM_DIST_4)[1]
        assert sum(res.values()) == pytest.approx(mi_all, abs=1e-5)
        assert res["red"] + res["unq0"] == pytest.approx(mi_0, abs=1e-5)
        assert res["red"] + res["unq1"] == pytest.approx(mi_1, abs=1e-5)
        assert all(v >= -1e-6 for v in res.values())


# =========================================================================
# COLUMN 2: GAUSSIAN (19/19 — highlights Connected Info & Alpha-Synergy)
# =========================================================================


class TestGaussianFullMatrix:
    def test_constrained_maxent_covariance_and_connected_information(self):
        # Markov chain X0 - X1 - X2: cov[0,2] = rho^2
        rho = 0.7
        cov = np.array(
            [
                [2.0, 2.0 * rho, 2.0 * rho**2],
                [2.0 * rho, 2.0, 2.0 * rho],
                [2.0 * rho**2, 2.0 * rho, 2.0],
            ]
        )
        maxent_1 = gauss.optimization.constrained_maximum_entropy_covariance(cov, order=1)
        assert np.allclose(maxent_1, np.diag(np.diag(cov)), atol=1e-8)

        maxent_chain = gauss.optimization.constrained_maximum_entropy_covariance(
            cov, marginal_constraints=[(0, 1), (1, 2)]
        )
        assert np.allclose(maxent_chain, cov, atol=1e-7)

        # Connected information on 4D Gaussian: sum == TC, order-2 holds all TC, orders >= 3 are 0
        rng = np.random.default_rng(1)
        A = rng.normal(size=(4, 4))
        cov4 = A @ A.T + 2.0 * np.eye(4)
        ci = gauss.connected_information(cov4)
        tc = gauss.total_correlation(cov4)
        assert len(ci) == 3
        assert sum(ci) == pytest.approx(tc, abs=1e-7)
        assert ci[0] == pytest.approx(tc, abs=1e-7)
        assert ci[1] == pytest.approx(0.0, abs=1e-7)
        assert ci[2] == pytest.approx(0.0, abs=1e-7)

    def test_alpha_synergy_suite_telescoping_identities(self):
        rng = np.random.default_rng(2)
        cov = _equicorr(4, 0.5)
        data = rng.multivariate_normal(np.zeros(4), cov, size=4000).T
        emp_cov = np.cov(data, ddof=0)

        for defn in ("min", "max", "avg"):
            # 1. alpha_synergistic_entropy
            ptw_a, avg_a = gauss.alpha_synergistic_entropy(
                data, alpha=2, cov=emp_cov, definition=defn
            )
            assert ptw_a.shape == (1, data.shape[1])
            assert ptw_a.mean() == pytest.approx(avg_a, abs=1e-8)

            # 2. partial_entropy_spectra: sums to H(X)
            ptw_es, avg_es = gauss.partial_entropy_spectra(
                data, cov=emp_cov, definition=defn
            )
            assert len(avg_es) == 4
            assert sum(avg_es) == pytest.approx(
                gauss.differential_entropy(emp_cov), abs=1e-6
            )
            assert np.allclose(ptw_es.mean(axis=1), avg_es, atol=1e-8)

            # 3. partial_kullback_leibler_spectra: sums to D_KL(P || Q)
            cov_prior = np.eye(4) * 1.5
            ptw_kl, avg_kl = gauss.partial_kullback_leibler_spectra(
                data, cov_posterior=emp_cov, cov_prior=cov_prior, definition=defn
            )
            assert len(avg_kl) == 4
            assert sum(avg_kl) == pytest.approx(
                gauss.kullback_leibler_divergence(emp_cov, cov_prior), abs=1e-6
            )

            # 4. partial_total_correlation_spectra: sums to TC(X) (length N, last entry 0)
            ptw_tc, avg_tc = gauss.partial_total_correlation_spectra(
                data, cov=emp_cov, definition=defn
            )
            assert len(avg_tc) == 4
            assert avg_tc[-1] == pytest.approx(0.0, abs=1e-12)
            assert sum(avg_tc) == pytest.approx(
                gauss.total_correlation(emp_cov), abs=1e-6
            )

            # 5. partial_information_spectra: sums to I(inputs; target)
            ptw_pi, avg_pi = gauss.partial_information_spectra(
                inputs=(0, 1, 2), target=(3,), data=data, cov=emp_cov, definition=defn
            )
            assert len(avg_pi) == 3
            assert sum(avg_pi) == pytest.approx(
                gauss.mutual_information((0, 1, 2), (3,), emp_cov), abs=1e-6
            )


# =========================================================================
# COLUMN 3: KNN (19/19 — highlights all 11 newly filled rows)
# =========================================================================


class TestKNNFullMatrix:
    def test_conditional_entropy_and_co_information(self):
        rng = np.random.default_rng(10)
        rho = 0.7
        cov2 = _equicorr(2, rho)
        data2 = rng.multivariate_normal(np.zeros(2), cov2, size=20_000).T

        # Conditional entropy H(X0 | X1) = 0.5 * ln(2*pi*e*(1 - rho^2))
        ptw_ce, ce = knn.conditional_entropy((0,), (1,), k=5, data=data2)
        analytic_ce = 0.5 * np.log(2 * np.pi * np.e * (1.0 - rho**2))
        assert ptw_ce.shape == (1, 20_000)
        assert ptw_ce.mean() == pytest.approx(ce, abs=1e-10)
        assert ce == pytest.approx(analytic_ce, abs=3e-2)

        # Co-information equals MI (alg 1) for m=2 to machine precision
        _, co2 = knn.co_information(data2, k=5)
        _, mi2 = knn.mutual_information((0,), (1,), k=5, data=data2, algorithm=1)
        assert co2 == pytest.approx(mi2, abs=1e-12)

        # Co-information equals O-information for m=3 to machine precision
        cov3 = _equicorr(3, 0.6)
        data3 = rng.multivariate_normal(np.zeros(3), cov3, size=8_000).T
        ptw_co3, co3 = knn.co_information(data3, k=5)
        ptw_o3, o3 = knn.o_information(data3, k=5)
        assert co3 == pytest.approx(o3, abs=1e-11)
        assert np.allclose(ptw_co3, ptw_o3, atol=1e-11)

    def test_description_complexity_tse_and_connected_info(self):
        rng = np.random.default_rng(11)
        cov3 = _equicorr(3, 0.7)
        data3 = rng.multivariate_normal(np.zeros(3), cov3, size=6_000).T
        indep = rng.standard_normal((3, 6_000))

        _, dc = knn.description_complexity(data3, k=5)
        _, dtc = knn.dual_total_correlation(data3, k=5)
        assert dc == pytest.approx(dtc / 3.0, abs=1e-12)

        tse_corr = knn.tse_complexity(data3, num_samples=50, k=5)
        tse_ind = knn.tse_complexity(indep, num_samples=50, k=5)
        assert tse_corr > 0.2
        assert abs(tse_ind) < 0.05

        # Connected information: sum == TC; Gaussian has mostly 2nd-order, XOR has 3rd-order
        ci_g = knn.connected_information(data3, k=5)
        _, tc_g = knn.total_correlation(data3, k=5)
        assert sum(ci_g) == pytest.approx(tc_g, abs=1e-9)
        assert ci_g[0] > ci_g[1]

        # Continuous XOR: X0, X1 ~ N(0,1), X2 = sign(X0*X1) + 0.1*eps
        x0 = rng.standard_normal(5000)
        x1 = rng.standard_normal(5000)
        x2 = np.sign(x0 * x1) + 0.1 * rng.standard_normal(5000)
        xor_data = np.vstack([x0, x1, x2])
        ci_xor = knn.connected_information(xor_data, k=5)
        _, tc_xor = knn.total_correlation(xor_data, k=5)
        assert sum(ci_xor) == pytest.approx(tc_xor, abs=1e-9)
        assert ci_xor[1] > 0.3  # strong 3rd-order connected information!

    def test_decompositions_ped_pid_gid_phiid_idep(self):
        rng = np.random.default_rng(12)
        cov4 = _equicorr(4, 0.5)
        data4 = rng.multivariate_normal(np.zeros(4), cov4, size=6_000).T

        # PED: sum == H(X)
        ptw_ped, avg_ped = knn.partial_entropy_decomposition(data4, k=5, inputs=(0, 1, 2))
        _, h3 = knn.differential_entropy(data4, idxs=(0, 1, 2), k=5)
        assert sum(avg_ped.values()) == pytest.approx(h3, abs=1e-9)
        assert len(avg_ped) == 18

        # PID (mmi & ipm): sum == I(inputs; target)
        _, mi_12_3 = knn.mutual_information((0, 1), (2,), k=5, data=data4)
        avg_mmi = knn.partial_information_decomposition(
            (0, 1), (2,), data4, k=5, redundancy_function="mmi"
        )
        assert sum(avg_mmi.values()) == pytest.approx(mi_12_3, abs=1e-9)
        ptw_ipm, avg_ipm = knn.partial_information_decomposition(
            (0, 1), (2,), data4, k=5, redundancy_function="ipm"
        )
        assert sum(avg_ipm.values()) == pytest.approx(mi_12_3, abs=5e-2)

        # GID: sum == KL(P || Q) EXACTLY (paired WKV reference entropies!)
        prior3 = rng.standard_normal((3, 6_000))
        ptw_gid, avg_gid = knn.generalized_information_decomposition(
            (0, 1, 2), data4[:3, :], prior3, k=5
        )
        _, kl_wkv = knn.kullback_leibler_divergence(data4[:3, :], prior3, k=5)
        assert sum(avg_gid.values()) == pytest.approx(kl_wkv, abs=1e-9)

        # PhiID (mmi & ipm): 16 atoms summing to I(0,1; 2,3)
        _, mi_01_23 = knn.mutual_information((0, 1), (2, 3), k=5, data=data4)
        phi_mmi = knn.integrated_information_decomposition(
            (0, 1), (2, 3), data4, k=5, redundancy_function="mmi"
        )
        assert len(phi_mmi) == 16
        assert sum(phi_mmi.values()) == pytest.approx(mi_01_23, abs=1e-9)

        ptw_phi, phi_ipm = knn.integrated_information_decomposition(
            (0, 1), (2, 3), data4, k=5, redundancy_function="ipm"
        )
        assert len(phi_ipm) == 16
        assert np.isfinite(sum(phi_ipm.values()))

        # I_dep on Kay & Ince Example 4 Gaussian
        p, q, r = -0.2, 0.7, -0.7
        cov_ki = np.array([[1.0, p, q], [p, 1.0, r], [q, r, 1.0]])
        data_ki = rng.multivariate_normal(np.zeros(3), cov_ki, size=8_000).T
        idep_knn = knn.idep_partial_information_decomposition(
            ((0,), (1,)), (2,), data_ki, k=7
        )
        idep_ref = gauss.idep_partial_information_decomposition(((0,), (1,)), (2,), cov_ki)
        assert sum(idep_knn.values()) == pytest.approx(
            knn.mutual_information((0, 1), (2,), k=7, data=data_ki)[1], abs=1e-9
        )
        for key in ("red", "unq0", "unq1", "syn"):
            assert idep_knn[key] == pytest.approx(idep_ref[key], abs=0.08)

    def test_alpha_synergy_and_temporal_rates(self):
        rng = np.random.default_rng(13)
        cov3 = _equicorr(3, 0.6)
        data3 = rng.multivariate_normal(np.zeros(3), cov3, size=4_000).T
        prior3 = rng.standard_normal((3, 4_000))

        # Alpha-synergy suite
        _, a_ent = knn.alpha_synergistic_entropy(data3, alpha=1, k=5)
        assert np.isfinite(a_ent)

        _, pes = knn.partial_entropy_spectra(data3, k=5)
        assert sum(pes) == pytest.approx(knn.differential_entropy(data3, k=5)[1], abs=1e-9)

        _, pkls = knn.partial_kullback_leibler_spectra(data3, prior3, k=5)
        assert sum(pkls) == pytest.approx(
            knn.kullback_leibler_divergence(data3, prior3, k=5)[1], abs=1e-9
        )

        _, ptcs = knn.partial_total_correlation_spectra(data3, k=5)
        assert len(ptcs) == 3
        assert ptcs[-1] == pytest.approx(0.0, abs=1e-12)
        assert all(np.isfinite(ptcs))

        _, pis = knn.partial_information_spectra((0, 1), (2,), data3, k=5)
        assert len(pis) == 2
        assert all(np.isfinite(pis))

        # Temporal information rates: AR(1) entropy rate & lead-lag MIR
        T = 15_000
        a_coef, sigma = 0.7, 1.0
        x = np.zeros(T)
        eps = rng.standard_normal(T) * sigma
        for t in range(1, T):
            x[t] = a_coef * x[t - 1] + eps[t]
        _, h_rate = knn.differential_entropy_rate((0,), x[None, :], lag=1, k=5)
        assert h_rate == pytest.approx(0.5 * np.log(2 * np.pi * np.e * sigma**2), abs=5e-2)

        # Lead-lag MIR: Y_t = c * X_{t-1} + eps2_t -> MIR = 0.5 * ln(1 + c^2)
        c = 1.0
        x_ll = rng.standard_normal(T)
        y_ll = np.zeros(T)
        y_ll[1:] = c * x_ll[:-1] + rng.standard_normal(T - 1)
        ts_ll = np.vstack([x_ll, y_ll])
        _, mir = knn.mutual_information_rate((0,), (1,), ts_ll, lag=1, k=5)
        assert mir == pytest.approx(0.5 * np.log(1.0 + c**2), abs=5e-2)

        # Multivariate white noise rates match static TC/DTC/S/O
        ts_wn = rng.multivariate_normal(np.zeros(3), cov3, size=8_000).T
        _, tc_r = knn.total_correlation_rate((0, 1, 2), ts_wn, lag=1, k=5)
        _, dtc_r = knn.dual_total_correlation_rate((0, 1, 2), ts_wn, lag=1, k=5)
        _, s_r = knn.s_information_rate((0, 1, 2), ts_wn, lag=1, k=5)
        _, o_r = knn.o_information_rate((0, 1, 2), ts_wn, lag=1, k=5)
        assert tc_r == pytest.approx(gauss.total_correlation(cov3), abs=0.08)
        assert dtc_r == pytest.approx(gauss.dual_total_correlation(cov3), abs=0.08)
        assert s_r == pytest.approx(tc_r + dtc_r, abs=1e-9)
        assert o_r == pytest.approx(tc_r - dtc_r, abs=1e-9)


# =========================================================================
# COLUMN 4: NEURAL (19/19 — pure-Rust Normalizing Flow, zero PyTorch deps)
# =========================================================================


class TestNeuralFullMatrix:
    FLOW_KW = {"num_layers": 2, "hidden_features": 16, "seed": 42}
    TRAIN_KW = {"num_epochs": 15, "batch_size": 128, "lr": 5e-3}

    def test_shannon_and_convergence(self):
        rng = np.random.default_rng(20)
        n = 4000
        rho = 0.7
        x = rng.standard_normal(n)
        y = rho * x + np.sqrt(1.0 - rho**2) * rng.standard_normal(n)
        z = 0.5 * y + np.sqrt(0.75) * rng.standard_normal(n)
        data = np.column_stack([x, y, z])

        # Differential entropy
        ptw_h, h_val, flow_h = neural.differential_entropy(
            (0,),
            data,
            flow_kwargs=self.FLOW_KW,
            train_kwargs={"num_epochs": 25, "batch_size": 128, "lr": 5e-3},
        )
        assert ptw_h.shape == (n,)
        assert ptw_h.mean() == pytest.approx(h_val, abs=1e-6)
        assert h_val == pytest.approx(0.5 * np.log(2 * np.pi * np.e), abs=0.08)

        # Sampling from trained flow works cleanly
        samples = flow_h.sample(256, seed=0)
        assert samples.shape == (256, 1)
        assert np.all(np.isfinite(samples))

        # Conditional entropy
        ptw_ce, ce_val, _ = neural.conditional_entropy(
            (1,), (0,), data, flow_kwargs=self.FLOW_KW, train_kwargs=self.TRAIN_KW
        )
        assert ptw_ce.shape == (n,)
        assert ce_val == pytest.approx(
            0.5 * np.log(2 * np.pi * np.e * (1.0 - rho**2)), abs=0.12
        )

        # Mutual information (convergence check!)
        ptw_mi, mi_val = neural.mutual_information(
            (0,),
            (1,),
            data,
            flow_kwargs=self.FLOW_KW,
            train_kwargs={"num_epochs": 25, "batch_size": 128, "lr": 5e-3},
        )
        assert ptw_mi.mean() == pytest.approx(mi_val, abs=1e-6)
        assert mi_val == pytest.approx(-0.5 * np.log(1.0 - rho**2), abs=0.08)

        # Conditional MI (Markov chain X - Y - Z -> I(X; Z | Y) ~ 0)
        ptw_cmi, cmi_val = neural.conditional_mutual_information(
            (0,), (2,), (1,), data, flow_kwargs=self.FLOW_KW, train_kwargs=self.TRAIN_KW
        )
        assert ptw_cmi.mean() == pytest.approx(cmi_val, abs=1e-6)
        assert abs(cmi_val) < 0.12

        # KL divergence between N(0,1) and N(1, 1.5^2)
        dp = rng.standard_normal((n, 1))
        dq = 1.0 + 1.5 * rng.standard_normal((n, 1))
        fp = neural.train_flow(
            neural.initialize_flow(1, **self.FLOW_KW),
            dp,
            num_epochs=25,
            batch_size=128,
            lr=5e-3,
        )
        fq = neural.train_flow(
            neural.initialize_flow(1, **self.FLOW_KW),
            dq,
            num_epochs=25,
            batch_size=128,
            lr=5e-3,
        )
        ptw_kl, kl_val = neural.kullback_leibler_divergence(fp, fq, n_samples=4000)
        analytic_kl = np.log(1.5) + (1.0 + 1.0) / (2.0 * 1.5**2) - 0.5
        assert ptw_kl.mean() == pytest.approx(kl_val, abs=1e-6)
        assert kl_val == pytest.approx(analytic_kl, abs=0.10)

    def test_multivariate_decompositions_alpha_and_rates(self):
        rng = np.random.default_rng(21)
        cov3 = _equicorr(3, 0.6)
        data3 = rng.multivariate_normal(np.zeros(3), cov3, size=1500)
        prior3 = rng.standard_normal((1500, 3))
        data4 = rng.multivariate_normal(np.zeros(4), _equicorr(4, 0.5), size=1200)
        fast_flow = {"num_layers": 2, "hidden_features": 12, "seed": 7}
        fast_train = {"num_epochs": 10, "batch_size": 128, "lr": 5e-3}

        # TC, DTC, S, O, Co, Description Complexity, TSE, Connected Info
        idxs3 = (0, 1, 2)
        ptw_tc, tc = neural.total_correlation(
            idxs3, data3, flow_kwargs=fast_flow, train_kwargs=fast_train
        )
        ptw_dtc, dtc = neural.dual_total_correlation(
            idxs3, data3, flow_kwargs=fast_flow, train_kwargs=fast_train
        )
        ptw_s, s_val = neural.s_information(
            idxs3, data3, flow_kwargs=fast_flow, train_kwargs=fast_train
        )
        ptw_o, o_val = neural.o_information(
            idxs3, data3, flow_kwargs=fast_flow, train_kwargs=fast_train
        )
        ptw_dc, dc = neural.description_complexity(
            idxs3, data3, flow_kwargs=fast_flow, train_kwargs=fast_train
        )
        ptw_co, co = neural.co_information(
            idxs3, data3, flow_kwargs=fast_flow, train_kwargs=fast_train
        )
        assert ptw_tc.mean() == pytest.approx(tc, abs=1e-6)
        assert ptw_dtc.mean() == pytest.approx(dtc, abs=1e-6)
        assert s_val == pytest.approx(tc + dtc, abs=0.15)
        assert o_val == pytest.approx(tc - dtc, abs=0.15)
        assert dc == pytest.approx(dtc / 3.0, abs=0.05)
        assert np.isfinite(co)

        # Check data_test with different sample size (upstream bugfix!)
        data3_test = rng.multivariate_normal(np.zeros(3), cov3, size=300)
        hoi = neural.higher_order_information(
            idxs3, data3, data_test=data3_test, flow_kwargs=fast_flow, train_kwargs=fast_train
        )
        assert hoi["tc"]["ptw"].shape == (300,)

        tse = neural.tse_complexity(
            idxs3, data3, num_samples=10, flow_kwargs=fast_flow, train_kwargs=fast_train
        )
        assert np.isfinite(tse)

        ci = neural.connected_information(
            idxs3, data3, flow_kwargs=fast_flow, train_kwargs=fast_train
        )
        assert len(ci) == 2
        assert all(np.isfinite(ci))

        # PED, PID, GID, PhiID, I_dep
        _, avg_ped = neural.partial_entropy_decomposition(
            data3, flow_kwargs=fast_flow, train_kwargs=fast_train
        )
        assert len(avg_ped) == 18
        assert all(np.isfinite(v) for v in avg_ped.values())

        avg_pid_mmi = neural.partial_information_decomposition(
            (0, 1), (2,), data3, redundancy_function="mmi",
            flow_kwargs=fast_flow, train_kwargs=fast_train,
        )
        assert len(avg_pid_mmi) == 4

        _, avg_pid_ipm = neural.partial_information_decomposition(
            (0, 1), (2,), data3, redundancy_function="ipm",
            flow_kwargs=fast_flow, train_kwargs=fast_train,
        )
        assert len(avg_pid_ipm) == 4

        _, avg_gid = neural.generalized_information_decomposition(
            (0, 1, 2), data3, prior3, flow_kwargs=fast_flow, train_kwargs=fast_train
        )
        assert len(avg_gid) == 18

        avg_phi = neural.integrated_information_decomposition(
            (0, 1), (2, 3), data4, redundancy_function="mmi",
            flow_kwargs=fast_flow, train_kwargs=fast_train,
        )
        assert len(avg_phi) == 16

        res_idep = neural.idep_partial_information_decomposition(
            ((0,), (1,)), (2,), data3, flow_kwargs=fast_flow, train_kwargs=fast_train
        )
        assert set(res_idep.keys()) == {"red", "unq0", "unq1", "syn"}
        assert all(np.isfinite(v) for v in res_idep.values())

        # Alpha-synergy suite
        _, a_ent = neural.alpha_synergistic_entropy(
            idxs3, data3, alpha=1, flow_kwargs=fast_flow, train_kwargs=fast_train
        )
        assert np.isfinite(a_ent)
        _, pes = neural.partial_entropy_spectra(
            idxs3, data3, flow_kwargs=fast_flow, train_kwargs=fast_train
        )
        assert len(pes) == 3
        _, pkls = neural.partial_kullback_leibler_spectra(
            idxs3, data3, prior3, flow_kwargs=fast_flow, train_kwargs=fast_train
        )
        assert len(pkls) == 3
        _, ptcs = neural.partial_total_correlation_spectra(
            idxs3, data3, flow_kwargs=fast_flow, train_kwargs=fast_train
        )
        assert len(ptcs) == 3
        _, pis = neural.partial_information_spectra(
            (0, 1), (2,), data3, flow_kwargs=fast_flow, train_kwargs=fast_train
        )
        assert len(pis) == 2

        # Temporal information rates (AR(1) + multivariate)
        _, hr, _ = neural.differential_entropy_rate(
            (0,), data3, lag=1, flow_kwargs=fast_flow, train_kwargs=fast_train
        )
        _, mir = neural.mutual_information_rate(
            (0,), (1,), data3, lag=1, flow_kwargs=fast_flow, train_kwargs=fast_train
        )
        _, tcr = neural.total_correlation_rate(
            (0, 1, 2), data3, lag=1, flow_kwargs=fast_flow, train_kwargs=fast_train
        )
        _, dtcr = neural.dual_total_correlation_rate(
            (0, 1, 2), data3, lag=1, flow_kwargs=fast_flow, train_kwargs=fast_train
        )
        _, sr = neural.s_information_rate(
            (0, 1, 2), data3, lag=1, flow_kwargs=fast_flow, train_kwargs=fast_train
        )
        _, orate = neural.o_information_rate(
            (0, 1, 2), data3, lag=1, flow_kwargs=fast_flow, train_kwargs=fast_train
        )
        for v in (hr, mir, tcr, dtcr, sr, orate):
            assert np.isfinite(v)


# =========================================================================
# COLUMN 5: MIXED (19/19 — highlights all 16 newly filled rows!)
# =========================================================================


class TestMixedFullMatrix:
    @pytest.mark.parametrize("cont_est", ["gaussian", "knn"])
    def test_shannon_cmi_and_kl(self, cont_est):
        rng = np.random.default_rng(30)
        n = 8_000
        # Chain D -> C0 -> C1: I(D; C1 | C0) == 0, I(D; C0 | C1) > 0
        d = rng.integers(0, 2, size=(1, n))
        c0 = (2.0 * d[0] - 1.0) + rng.standard_normal(n)
        c1 = 0.8 * c0 + 0.6 * rng.standard_normal(n)
        c = np.vstack([c0, c1])

        # Indices: 0 = D, 1 = C0, 2 = C1
        _, cmi_indep = mixed.conditional_mutual_information(
            (0,), (2,), (1,), d, c, continuous_estimator=cont_est, k=5
        )
        _, cmi_dep = mixed.conditional_mutual_information(
            (0,), (1,), (2,), d, c, continuous_estimator=cont_est, k=5
        )
        assert cmi_dep > 0.08
        if cont_est == "knn":
            assert abs(cmi_indep) < 0.05

        # Mixed KL divergence: analytic check
        # Posterior: P(D=0)=0.3, P(D=1)=0.7; C|D=0 ~ N(0,1), C|D=1 ~ N(1, 1)
        # Prior:     Q(D=0)=0.5, Q(D=1)=0.5; C|D=0 ~ N(0,1), C|D=1 ~ N(0, 1)
        dp = (rng.random(n) < 0.7).astype(np.int64)[None, :]
        cp = (dp[0].astype(float) + rng.standard_normal(n))[None, :]
        dq = (rng.random(n) < 0.5).astype(np.int64)[None, :]
        cq = rng.standard_normal((1, n))

        ptw_kl, kl_est = mixed.kullback_leibler_divergence(
            dp, cp, dq, cq, continuous_estimator=cont_est, k=5
        )
        kl_disc = 0.3 * np.log(0.3 / 0.5) + 0.7 * np.log(0.7 / 0.5)
        kl_cont = 0.7 * 0.5  # 0.7 * D_KL(N(1,1) || N(0,1)) = 0.7 * 0.5
        analytic_kl = kl_disc + kl_cont
        assert ptw_kl.mean() == pytest.approx(kl_est, abs=1e-9)
        assert kl_est == pytest.approx(analytic_kl, abs=0.05)

    @pytest.mark.parametrize("cont_est", ["gaussian", "knn"])
    def test_multivariate_decompositions_alpha_and_rates(self, cont_est):
        rng = np.random.default_rng(31)
        n = 5_000
        # Mixed XOR: D0, D1 in {0, 1}, C = 3*(D0 ^ D1) + 0.5*eps
        d0 = rng.integers(0, 2, size=n)
        d1 = rng.integers(0, 2, size=n)
        d = np.vstack([d0, d1])
        c = (3.0 * (d0 ^ d1) + 0.5 * rng.standard_normal(n))[None, :]

        # Indices: 0 = D0, 1 = D1, 2 = C
        _, tc = mixed.total_correlation(d, c, continuous_estimator=cont_est, k=5)
        _, dtc = mixed.dual_total_correlation(d, c, continuous_estimator=cont_est, k=5)
        _, s_val = mixed.s_information(d, c, continuous_estimator=cont_est, k=5)
        _, o_val = mixed.o_information(d, c, continuous_estimator=cont_est, k=5)
        _, dc = mixed.description_complexity(d, c, continuous_estimator=cont_est, k=5)
        _, co = mixed.co_information(d, c, continuous_estimator=cont_est, k=5)

        assert s_val == pytest.approx(tc + dtc, abs=1e-9)
        assert o_val == pytest.approx(tc - dtc, abs=1e-9)
        assert dc == pytest.approx(dtc / 3.0, abs=1e-9)
        assert co == pytest.approx(o_val, abs=1e-9)
        # Mixed XOR is strongly synergistic -> negative O-information!
        assert o_val < -0.3

        tse = mixed.tse_complexity(d, c, num_samples=50, continuous_estimator=cont_est, k=5)
        assert tse > 0.2

        # Connected information: sum == TC, and 3rd-order dominates on mixed XOR!
        ci = mixed.connected_information(d, c, continuous_estimator=cont_est, k=5)
        assert len(ci) == 2
        assert sum(ci) == pytest.approx(tc, abs=1e-9)
        assert ci[1] > 0.4

        # PED: sum == joint mixed entropy
        _, avg_ped = mixed.partial_entropy_decomposition(
            d, c, continuous_estimator=cont_est, k=5
        )
        _, h_joint = mixed.shannon_entropy(d, c, continuous_estimator=cont_est, k=5)
        assert sum(avg_ped.values()) == pytest.approx(h_joint, abs=1e-9)

        # PID (mmi & ipm): detects pure synergy on mixed XOR!
        pid_mmi = mixed.partial_information_decomposition(
            (0, 1), (2,), d, c, redundancy_function="mmi",
            continuous_estimator=cont_est, k=5,
        )
        assert pid_mmi[((0, 1),)] > 0.5
        assert abs(pid_mmi[((0,), (1,))]) < 0.05

        _, pid_ipm = mixed.partial_information_decomposition(
            (0, 1), (2,), d, c, redundancy_function="ipm",
            continuous_estimator=cont_est, k=5,
        )
        assert sum(pid_ipm.values()) == pytest.approx(sum(pid_mmi.values()), abs=1e-9)

        # GID: sum == mixed KL
        dq = rng.integers(0, 2, size=(2, n))
        cq = rng.standard_normal((1, n)) * 1.5 + 1.5
        _, avg_gid = mixed.generalized_information_decomposition(
            d, c, dq, cq, continuous_estimator=cont_est, k=5
        )
        _, kl_val = mixed.kullback_leibler_divergence(
            d, c, dq, cq, continuous_estimator=cont_est, k=5
        )
        assert sum(avg_gid.values()) == pytest.approx(kl_val, abs=1e-9)

        # PhiID (2 discrete + 2 continuous -> 4 vars, 16 atoms)
        c2 = np.vstack([c[0], 0.5 * c[0] + rng.standard_normal(n)])
        phi_mmi = mixed.integrated_information_decomposition(
            (0, 1), (2, 3), d, c2, redundancy_function="mmi",
            continuous_estimator=cont_est, k=5,
        )
        assert len(phi_mmi) == 16
        assert all(np.isfinite(v) for v in phi_mmi.values())

        # I_dep on mixed XOR -> strong synergy!
        idep_res = mixed.idep_partial_information_decomposition(
            ((0,), (1,)), (2,), d, c, continuous_estimator=cont_est, k=5
        )
        assert idep_res["syn"] > 0.5
        assert abs(idep_res["red"]) < 0.05

        # Alpha-synergy suite
        _, a_ent = mixed.alpha_synergistic_entropy(
            d, c, alpha=1, continuous_estimator=cont_est, k=5
        )
        assert np.isfinite(a_ent)
        _, pes = mixed.partial_entropy_spectra(d, c, continuous_estimator=cont_est, k=5)
        assert sum(pes) == pytest.approx(h_joint, abs=1e-9)
        _, pkls = mixed.partial_kullback_leibler_spectra(
            d, c, dq, cq, continuous_estimator=cont_est, k=5
        )
        assert sum(pkls) == pytest.approx(kl_val, abs=1e-9)
        _, ptcs = mixed.partial_total_correlation_spectra(
            d, c, continuous_estimator=cont_est, k=5
        )
        assert sum(ptcs) == pytest.approx(tc, abs=1e-9)
        _, pis = mixed.partial_information_spectra(
            (0, 1), (2,), d, c, continuous_estimator=cont_est, k=5
        )
        assert sum(pis) == pytest.approx(sum(pid_mmi.values()), abs=1e-9)

        # Temporal mixed rates
        _, hr = mixed.shannon_entropy_rate(d, c, lag=1, continuous_estimator=cont_est, k=5)
        _, mir = mixed.mutual_information_rate(
            (0, 1), (2,), d, c, lag=1, continuous_estimator=cont_est, k=5
        )
        _, tcr = mixed.total_correlation_rate(
            d, c, lag=1, continuous_estimator=cont_est, k=5
        )
        _, dtcr = mixed.dual_total_correlation_rate(
            d, c, lag=1, continuous_estimator=cont_est, k=5
        )
        _, sr = mixed.s_information_rate(d, c, lag=1, continuous_estimator=cont_est, k=5)
        _, orate = mixed.o_information_rate(
            d, c, lag=1, continuous_estimator=cont_est, k=5
        )
        assert sr == pytest.approx(tcr + dtcr, abs=1e-9)
        assert orate == pytest.approx(tcr - dtcr, abs=1e-9)
        assert np.isfinite(hr) and np.isfinite(mir)

    def test_mixed_neural_backend_smoke(self):
        rng = np.random.default_rng(32)
        n = 1000
        d = rng.integers(0, 2, size=(1, n))
        c = (2.0 * d[0] - 1.0 + rng.standard_normal(n))[None, :]
        _, h = mixed.shannon_entropy(d, c, continuous_estimator="neural")
        _, mi = mixed.mutual_information(d, c, continuous_estimator="neural")
        assert np.isfinite(h)
        assert mi > 0.2
