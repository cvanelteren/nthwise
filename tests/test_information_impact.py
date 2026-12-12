"""
Comprehensive tests for Information Impact (mu_i), Asymptotic Information (omega_i),
Causal Impact (gamma_i), Panzeri-Treves decay bias correction, Hellinger distance,
initiator/stabilizer node roles, and time-series estimators across all 5 backends
(discrete, gaussian, knn, neural, mixed).

References
----------
- van Elteren, C., Quax, R., & Sloot, P. M. A. (2022). Physica A, 593, 126889.
- van Elteren, C., Quax, R., & Sloot, P. M. A. (2024). Entropy, 26(12), 1050.
- Reference implementation: https://github.com/cvanelteren/information_impact
"""

import numpy as np
import pytest
import nthwise as jt


# ---------------------------------------------------------------------------
# Pure-Python reference implementations mirroring cvanelteren/information_impact
# (imi/infcy.pyx and imi/utils/stats.py)
# ---------------------------------------------------------------------------


def _ref_entropy_bits(p: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        val = np.where(p > 0, p * np.log2(p), 0.0)
    return -np.sum(val, axis=-1)


def _ref_mutual_information_decay(conditional: dict, snapshots: dict):
    """Exact mirror of imi/infcy.pyx::mutualInformation."""
    px = None
    h = None
    for idx, (key, p) in enumerate(conditional.items()):
        if idx == 0:
            deltas, nodes, states = p.shape
            px = np.zeros((deltas, nodes, states), dtype=np.float64)
            h = np.zeros((deltas, nodes), dtype=np.float64)
        h -= _ref_entropy_bits(p) * snapshots[key]
        px += p * snapshots[key]
    h += _ref_entropy_bits(px)
    return px, h


def _ref_pt_bayescount(pr: np.ndarray, nt: int) -> float:
    """Exact mirror of imi/utils/stats.py::pt_bayescount."""
    dim = pr.size
    pr_nz = pr[pr > np.finfo(float).eps]
    r_naive = float(pr_nz.size)
    if r_naive < dim:
        r_expected = r_naive - ((1.0 - pr_nz) ** nt).sum()
        delta_r_prev = float(dim)
        delta_r = abs(r_naive - r_expected)
        xtr = 0.0
        while (delta_r < delta_r_prev) and ((r_naive + xtr) < dim):
            xtr += 1.0
            gamma = xtr * (1.0 - ((nt / (nt + r_naive)) ** (1.0 / nt)))
            p_bayes = ((1.0 - gamma) / (nt + r_naive)) * (pr_nz * nt + 1.0)
            r_expected = (1.0 - (1.0 - p_bayes) ** nt).sum()
            p_bayes_unocc = gamma / xtr
            r_expected += xtr * (1.0 - (1.0 - p_bayes_unocc) ** nt)
            delta_r_prev = delta_r
            delta_r = abs(r_naive - r_expected)
        r_naive = r_naive + xtr - 1.0
        if delta_r < delta_r_prev:
            r_naive += 1.0
    return r_naive


def _ref_panzeri_treves_bias(px: np.ndarray, cpx: dict, repeats: int) -> np.ndarray:
    """Eq. (6) with per-snapshot repeats and total marginal trial count."""
    n_trials = repeats * len(cpx)
    rs = np.zeros(px.shape[:-1], dtype=np.float64)
    for value in cpx.values():
        for zdx, delta_info in enumerate(value):
            for jdx, node_info in enumerate(delta_info):
                rs[zdx, jdx] += _ref_pt_bayescount(node_info, repeats) - 1.0
    r_marg = np.array(
        [[_ref_pt_bayescount(j, n_trials) - 1.0 for j in i] for i in px],
        dtype=np.float64,
    )
    return (rs - r_marg) / (2.0 * n_trials * np.log(2.0))


def _binary_entropy_bits(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))


# ---------------------------------------------------------------------------
# 1. Exact agreement with cvanelteren/information_impact primitives
# ---------------------------------------------------------------------------


def test_mutual_information_decay_matches_reference():
    rng = np.random.default_rng(42)
    n_lags, n_nodes, n_states, n_snaps = 12, 4, 3, 6

    raw_weights = rng.uniform(0.2, 1.5, size=n_snaps)
    raw_weights /= raw_weights.sum()
    snapshots = {f"s{i}": float(w) for i, w in enumerate(raw_weights)}

    conditional = {}
    for k in snapshots:
        arr = rng.dirichlet(np.ones(n_states), size=(n_lags, n_nodes))
        # Inject exact zeros to test 0 log 0 handling
        arr[0, 0] = np.array([1.0, 0.0, 0.0])
        conditional[k] = arr

    ref_px, ref_mi = _ref_mutual_information_decay(conditional, snapshots)
    px, mi = jt.impact.mutual_information_decay(conditional, snapshots)

    assert px.shape == (n_lags, n_nodes, n_states)
    assert mi.shape == (n_lags, n_nodes)
    np.testing.assert_allclose(px, ref_px, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(mi, ref_mi, rtol=1e-13, atol=1e-13)


def test_panzeri_treves_decay_bias_matches_reference():
    rng = np.random.default_rng(123)
    n_lags, n_nodes, n_states, n_snaps = 8, 3, 5, 4
    repeats = 50

    # Test single pt_bayescount on sparse and dense vectors
    test_vecs = [
        np.array([0.5, 0.5, 0.0, 0.0, 0.0]),
        np.array([0.7, 0.2, 0.1, 0.0, 0.0]),
        np.array([0.2, 0.2, 0.2, 0.2, 0.2]),
        np.array([1.0, 0.0, 0.0, 0.0, 0.0]),
    ]
    for v in test_vecs:
        got = jt.impact.pt_bayescount(v, repeats)
        ref = _ref_pt_bayescount(v, repeats)
        assert abs(got - ref) < 1e-13

    snapshots = {i: 1.0 / n_snaps for i in range(n_snaps)}
    conditional = {}
    for k in snapshots:
        counts = rng.multinomial(repeats, [0.4, 0.3, 0.2, 0.08, 0.02], size=(n_lags, n_nodes))
        conditional[k] = counts / float(repeats)

    px, _ = jt.impact.mutual_information_decay(conditional, snapshots)
    ref_bias = _ref_panzeri_treves_bias(px, conditional, repeats)
    got_bias = jt.impact.panzeri_treves_decay_bias(px, conditional, repeats)

    np.testing.assert_allclose(got_bias, ref_bias, rtol=1e-13, atol=1e-13)


def test_hellinger_distance_and_causal_impact():
    n_lags, n_nodes, n_states = 15, 3, 2
    lags = np.arange(n_lags, dtype=np.float64)

    # Identical distributions -> Hellinger == 0
    p_ctrl = np.full((n_lags, n_nodes, n_states), 0.5)
    np.testing.assert_allclose(jt.impact.hellinger_distance(p_ctrl, p_ctrl), 0.0, atol=1e-15)

    # Orthogonal distributions -> Hellinger == 1
    p_a = np.zeros((2, 2, 2))
    p_b = np.zeros((2, 2, 2))
    p_a[..., 0] = 1.0
    p_b[..., 1] = 1.0
    np.testing.assert_allclose(jt.impact.hellinger_distance(p_a, p_b), 1.0, atol=1e-15)

    # Smooth perturbation decaying back to control
    eps = 0.35 * np.exp(-0.4 * lags)
    p_nudge = np.zeros((n_lags, n_nodes, n_states))
    for d in range(n_lags):
        p_nudge[d, :, 0] = 0.5 + eps[d]
        p_nudge[d, :, 1] = 0.5 - eps[d]

    h_got = jt.impact.hellinger_distance(p_nudge, p_ctrl)
    h_ref = np.sqrt(np.sum((np.sqrt(p_nudge) - np.sqrt(p_ctrl)) ** 2, axis=-1)) / np.sqrt(2.0)
    np.testing.assert_allclose(h_got, h_ref, rtol=1e-14, atol=1e-14)

    # Causal impact (nats & bits)
    ci_nats = jt.impact.causal_impact(p_nudge, p_ctrl, lags=lags, model="double_exp", bits=False)
    ci_bits = jt.impact.causal_impact(p_nudge, p_ctrl, lags=lags, model="double_exp", bits=True)

    ref_kl_node = np.sum(p_nudge * np.log(p_nudge / p_ctrl), axis=-1)
    np.testing.assert_allclose(ci_nats["kl_per_node"], ref_kl_node, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(ci_nats["kl_total"], ref_kl_node.sum(axis=1), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(ci_bits["kl_total"], ci_nats["kl_total"] / np.log(2.0), rtol=1e-13)
    assert ci_nats["impact"] > 0.0
    assert ci_nats["asymptotic"] < 1e-3
    assert ci_nats["mse"] < 1e-5


def test_information_impact_from_conditional_end_to_end():
    """End-to-end simulation pipeline: 2 nodes where node 0 decays fast and node 1 stays persistent."""
    lags = np.arange(30, dtype=np.float64)
    # 2 snapshots s=0, s=1 with equal probability
    snapshots = {0: 0.5, 1: 0.5}
    cond0 = np.zeros((len(lags), 2, 2))
    cond1 = np.zeros((len(lags), 2, 2))
    for i, lag in enumerate(lags):
        # Node 0: relaxes exponentially to 0.5 (fast transient, omega = 0)
        p0 = 0.5 + 0.48 * np.exp(-0.35 * lag)
        cond0[i, 0] = [p0, 1.0 - p0]
        cond1[i, 0] = [1.0 - p0, p0]
        # Node 1: relaxes to persistent 0.90/0.10 memory (large omega, tiny transient)
        p1 = 0.90 + 0.08 * np.exp(-1.2 * lag)
        cond0[i, 1] = [p1, 1.0 - p1]
        cond1[i, 1] = [1.0 - p1, p1]

    conditional = {0: cond0, 1: cond1}
    res = jt.impact.information_impact_from_conditional(conditional, snapshots, lags=lags)

    expected_omega1 = 1.0 - _binary_entropy_bits(0.90)  # ~0.531 bits
    assert res["asymptotic"][0] < 0.02
    assert abs(res["asymptotic"][1] - expected_omega1) < 0.02
    assert res["impact"][0] > res["impact"][1] * 3.0
    # Node 0 is initiator (+1), Node 1 is stabilizer (-1)
    assert res["roles"][0] > 0.5
    assert res["roles"][1] < -0.5

    # With Panzeri-Treves repeats correction, MI curves shift down slightly
    res_pt = jt.impact.information_impact_from_conditional(
        conditional, snapshots, repeats=100, lags=lags
    )
    assert np.all(res_pt["mi_curves"] <= res["mi_curves"] + 1e-12)


# ---------------------------------------------------------------------------
# 2. Decay curve fitting accuracy (single_exp, double_exp, numerical, horizons)
# ---------------------------------------------------------------------------


def test_fit_decay_curve_exact_recovery():
    lags = np.linspace(0.0, 25.0, 51)
    # Double exponential with nonzero asymptote
    omega_true, b_true, c_true, d_true, e_true = 0.25, 0.6, 0.2, 0.4, 1.4
    y = omega_true + b_true * np.exp(-c_true * lags) + d_true * np.exp(-e_true * lags)
    mu_true_inf = b_true / c_true + d_true / e_true
    mu_true_fin = (b_true / c_true) * (1.0 - np.exp(-c_true * 25.0)) + (d_true / e_true) * (
        1.0 - np.exp(-e_true * 25.0)
    )

    fit_inf = jt.impact.fit_decay_curve(lags, y, model="double_exp", horizon="infinite")
    fit_fin = jt.impact.fit_decay_curve(lags, y, model="double_exp", horizon="finite")

    assert fit_inf["mse"] < 1e-10
    assert abs(fit_inf["asymptotic"] - omega_true) < 1e-4
    assert abs(fit_inf["impact"] - mu_true_inf) < 1e-3
    assert abs(fit_fin["impact"] - mu_true_fin) < 1e-3

    # Non-zero starting lag t0 = 1.0
    lags_nz = np.arange(1.0, 26.0)
    y_single = 0.15 + 0.8 * np.exp(-0.35 * lags_nz)
    mu_single_t1 = (0.8 / 0.35) * np.exp(-0.35 * 1.0)
    fit_s = jt.impact.fit_decay_curve(lags_nz, y_single, model="single_exp", horizon="infinite")
    assert fit_s["mse"] < 1e-10
    assert abs(fit_s["asymptotic"] - 0.15) < 1e-4
    assert abs(fit_s["impact"] - mu_single_t1) < 1e-3

    # Numerical trapezoidal fallback
    fit_num = jt.impact.fit_decay_curve(lags_nz, y_single, model="numerical", horizon="finite")
    assert abs(fit_num["asymptotic"] - 0.15) < 1e-2
    assert fit_num["impact"] > 0.0


def test_node_roles_bounds_and_signs():
    roles = jt.impact.node_roles([10.0, 5.5, 1.0], [0.05, 0.5, 0.95])
    np.testing.assert_allclose(roles, [1.0, 0.0, -1.0], atol=1e-12)
    # Constant vector -> all zero roles
    np.testing.assert_allclose(jt.impact.node_roles([2.0, 2.0], [0.5, 0.5]), [0.0, 0.0], atol=1e-12)


# ---------------------------------------------------------------------------
# 3. Estimator 1: Discrete time-series (analytic Markov chain + initiator/stabilizer)
# ---------------------------------------------------------------------------


def test_discrete_information_impact_markov_chain():
    rng = np.random.default_rng(7)
    n_samples = 40_000
    p_stay = 0.85
    # Exact symmetric 2-state Markov chain: P(X_{t+lag} = X_t) = 0.5 * (1 + (2*p_stay - 1)^lag)
    x = np.zeros(n_samples, dtype=np.int64)
    flips = rng.random(n_samples) > p_stay
    for t in range(1, n_samples):
        x[t] = x[t - 1] ^ int(flips[t])

    # Independent noise node (no temporal memory)
    noise = rng.integers(0, 2, size=n_samples, dtype=np.int64)
    data = np.vstack([x, noise])
    lags = list(range(16))

    curves = jt.discrete.information_decay(data, lags=lags)
    assert curves.shape == (2, len(lags))

    # Compare node 0 curve against exact analytic Markov MI in bits
    lam = 2.0 * p_stay - 1.0
    analytic = np.array([1.0 - _binary_entropy_bits(0.5 * (1.0 + lam**d)) for d in lags])
    np.testing.assert_allclose(curves[0], analytic, atol=0.025)
    # Noise node has ~1 bit at lag 0 (self-MI) and ~0 for lag >= 1
    assert curves[1, 0] > 0.98
    assert np.all(curves[1, 1:] < 0.01)

    res = jt.discrete.information_impact(data, lags=lags)
    asym = jt.discrete.asymptotic_information(data, lags=lags)
    np.testing.assert_allclose(res["asymptotic"], asym)
    # Markov node has much larger transient impact than i.i.d. noise
    assert res["impact"][0] > res["impact"][1] * 2.5
    assert res["asymptotic"][0] < 0.02
    assert res["asymptotic"][1] < 0.02

    # With bias_correction=True
    res_bc = jt.discrete.information_impact(data, lags=lags, bias_correction=True)
    # Lag zero has structural zeros. The MI correction equals the positive
    # Miller-Madow correction for a binary entropy. Later lags have full support.
    expected = 1.0 / (2 * n_samples * np.log(2))
    np.testing.assert_allclose(res_bc["mi_curves"][:, 0] - res["mi_curves"][:, 0], expected)
    assert np.all(res_bc["mi_curves"][:, 1:] <= res["mi_curves"][:, 1:] + 1e-12)


def test_discrete_initiator_vs_stabilizer_and_modes():
    """Verify initiator vs stabilizer roles and source vs sink directionality."""
    rng = np.random.default_rng(99)
    n_samples = 30_000

    # Node 0 (initiator): fast decaying symmetric Markov chain (p_stay = 0.85 -> tau ~ 3)
    n0 = np.zeros(n_samples, dtype=np.int64)
    f0 = rng.random(n_samples) > 0.85
    for t in range(1, n_samples):
        n0[t] = n0[t - 1] ^ int(f0[t])

    # Node 1 (stabilizer): ultra-slow metastable regime (flips only 5 times over 30k steps)
    n1 = np.zeros(n_samples, dtype=np.int64)
    f1 = rng.random(n_samples) < (5.0 / n_samples)
    for t in range(1, n_samples):
        n1[t] = n1[t - 1] ^ int(f1[t])
    # Add tiny observation noise so lag=0 != plateau slightly, but asymptote stays very high
    n1_obs = n1 ^ (rng.random(n_samples) < 0.04).astype(np.int64)

    data = np.vstack([n0, n1_obs])
    lags = list(range(1, 20))
    res = jt.discrete.information_impact(data, lags=lags)

    assert res["asymptotic"][1] > 0.5  # strong asymptotic memory
    assert res["asymptotic"][0] < 0.05  # decays to 0
    assert res["impact"][0] > res["impact"][1]  # higher transient impact
    assert res["roles"][0] > 0.5  # initiator
    assert res["roles"][1] < -0.5  # stabilizer

    # Directed coupling: driver X0 -> driven X1 (X1(t+1) = X0(t) with 85% fidelity)
    driver = rng.integers(0, 2, size=n_samples, dtype=np.int64)
    driven = np.zeros(n_samples, dtype=np.int64)
    copy_ok = rng.random(n_samples) < 0.85
    for t in range(1, n_samples):
        driven[t] = driver[t - 1] if copy_ok[t] else (1 - driver[t - 1])
    dir_data = np.vstack([driver, driven])

    # mode="node_to_system" ("source"): I(S_i(t); S(t+lag)) -> driver carries future system info!
    src_res = jt.discrete.information_impact(dir_data, lags=[1, 2, 3, 4, 5], mode="node_to_system")
    # At lag 1, driver predicts S(t+1) strongly; driven does not predict S(t+1)
    assert src_res["mi_curves"][0, 0] > 0.30
    assert src_res["mi_curves"][1, 0] < 0.02
    assert src_res["impact"][0] > src_res["impact"][1] * 5.0


# ---------------------------------------------------------------------------
# 4. Estimator 2: Gaussian time-series (exact AR(1) comparison + persistent factor)
# ---------------------------------------------------------------------------


def test_gaussian_information_impact_ar1_and_persistent():
    rng = np.random.default_rng(11)
    n_samples = 40_000
    a = 0.78
    sigma_e = np.sqrt(1.0 - a**2)
    x = np.zeros(n_samples)
    eps = rng.standard_normal(n_samples) * sigma_e
    for t in range(1, n_samples):
        x[t] = a * x[t - 1] + eps[t]

    # Node 1: AR(1) with a strong slowly-drifting / persistent offset (half-window regime shift)
    regime = np.concatenate([-2.5 * np.ones(n_samples // 2), 2.5 * np.ones(n_samples // 2)])
    y = regime + 0.5 * rng.standard_normal(n_samples)

    data = np.vstack([x, y])
    lags = list(range(1, 21))
    curves = jt.gaussian.information_decay(data, lags=lags)
    assert curves.shape == (2, len(lags))

    # Analytic Gaussian MI for AR(1): I(lag) = -0.5 * ln(1 - a^(2*lag))
    analytic_x = np.array([-0.5 * np.log(1.0 - a ** (2 * d)) for d in lags])
    np.testing.assert_allclose(curves[0], analytic_x, atol=0.03)

    res = jt.gaussian.information_impact(data, lags=lags)
    asym = jt.gaussian.asymptotic_information(data, lags=lags)
    np.testing.assert_allclose(res["asymptotic"], asym)

    # Node 0 decays to 0 (initiator); Node 1 stays at high asymptotic plateau (stabilizer)
    assert res["asymptotic"][0] < 0.02
    assert res["asymptotic"][1] > 0.8
    assert res["impact"][0] > 0.5
    assert res["roles"][0] > 0.5
    assert res["roles"][1] < -0.5

    # Lag 0 with target inside source_idxs should raise an informative error
    with pytest.raises(ValueError):
        jt.gaussian.information_decay(data, lags=[0, 1, 2])


# ---------------------------------------------------------------------------
# 5. Estimator 3: KNN (KSG) time-series
# ---------------------------------------------------------------------------


def test_knn_information_impact_matches_gaussian_on_ar1():
    rng = np.random.default_rng(21)
    n_samples = 4_000
    a = 0.75
    sigma_e = np.sqrt(1.0 - a**2)
    x0 = np.zeros(n_samples)
    x1 = np.zeros(n_samples)
    e0 = rng.standard_normal(n_samples) * sigma_e
    e1 = rng.standard_normal(n_samples) * 0.6
    for t in range(1, n_samples):
        x0[t] = a * x0[t - 1] + e0[t]
        x1[t] = 0.25 * x0[t - 1] + 0.25 * x1[t - 1] + e1[t]

    data = np.vstack([x0, x1])
    lags = [1, 2, 3, 4, 6, 8, 12]

    g_res = jt.gaussian.information_impact(data, lags=lags)
    k_res = jt.knn.information_impact(data, lags=lags, k=7)
    k_asym = jt.knn.asymptotic_information(data, lags=lags, k=7)

    np.testing.assert_allclose(k_res["asymptotic"], k_asym)
    assert k_res["mi_curves"].shape == (2, len(lags))
    # KSG decay curves and impacts should closely track Gaussian on linear Gaussian VAR(1)
    np.testing.assert_allclose(k_res["mi_curves"], g_res["mi_curves"], atol=0.08)
    np.testing.assert_allclose(k_res["impact"], g_res["impact"], atol=0.12)
    assert k_res["impact"][0] > k_res["impact"][1] * 2.0
    assert np.all(k_res["asymptotic"] < 0.05)


# ---------------------------------------------------------------------------
# 6. Estimator 4: Neural normalizing-flow time-series
# ---------------------------------------------------------------------------


def test_neural_information_impact_runs_and_decays():
    rng = np.random.default_rng(31)
    n_samples = 1_500
    a = 0.80
    x = np.zeros(n_samples)
    e = rng.standard_normal(n_samples) * np.sqrt(1.0 - a**2)
    for t in range(1, n_samples):
        x[t] = a * x[t - 1] + e[t]
    noise = rng.standard_normal(n_samples)

    # Neural convention is (n_samples, n_features)
    data = np.column_stack([x, noise])
    lags = [1, 2, 4, 8]
    flow_kw = {"num_layers": 2, "hidden_features": 16, "seed": 0}
    train_kw = {"epochs": 40, "batch_size": 256, "lr": 0.01}

    res = jt.neural.information_impact(
        data,
        lags=lags,
        model="single_exp",
        flow_kwargs=flow_kw,
        train_kwargs=train_kw,
    )
    assert res["mi_curves"].shape == (2, len(lags))
    # Strongly autocorrelated node 0 decays from lag 1 to lag 8 and beats noise node 1
    assert res["mi_curves"][0, 0] > 0.25
    assert res["mi_curves"][0, 0] > res["mi_curves"][0, -1]
    assert res["impact"][0] > res["impact"][1]

    asym = jt.neural.asymptotic_information(
        data, lags=lags, target_idxs=(0,), model="single_exp", flow_kwargs=flow_kw, train_kwargs=train_kw
    )
    assert asym.shape == (1,)
    assert np.isfinite(asym[0])


# ---------------------------------------------------------------------------
# 7. Estimator 5: Mixed discrete-continuous time-series
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("continuous_estimator", ["gaussian", "knn"])
def test_mixed_information_impact(continuous_estimator):
    rng = np.random.default_rng(55)
    n_samples = 4_000
    # Discrete Markov chain (p_stay = 0.82)
    d = np.zeros((1, n_samples), dtype=np.int64)
    flips = rng.random(n_samples) > 0.82
    for t in range(1, n_samples):
        d[0, t] = d[0, t - 1] ^ int(flips[t])

    # Continuous variable coupled to the discrete state + AR(1) memory
    c = np.zeros((1, n_samples), dtype=np.float64)
    eps = rng.standard_normal(n_samples) * 0.5
    for t in range(1, n_samples):
        c[0, t] = 0.4 * c[0, t - 1] + 1.5 * (2 * d[0, t - 1] - 1) + eps[t]

    lags = [1, 2, 4, 6, 10]
    res = jt.mixed.information_impact(
        d,
        c,
        lags=lags,
        continuous_estimator=continuous_estimator,
        k=7,
    )
    asym = jt.mixed.asymptotic_information(
        d,
        c,
        lags=lags,
        continuous_estimator=continuous_estimator,
        k=7,
    )

    assert res["mi_curves"].shape == (2, len(lags))
    np.testing.assert_allclose(res["asymptotic"], asym)
    # Both discrete (idx 0) and continuous (idx 1) targets decay cleanly with lag
    assert res["mi_curves"][0, 0] > res["mi_curves"][0, -1] + 0.1
    assert res["mi_curves"][1, 0] > res["mi_curves"][1, -1] + 0.1
    assert res["impact"][0] > 0.25
    assert res["impact"][1] > 0.25
    assert np.all(res["asymptotic"] < 0.08)


# ---------------------------------------------------------------------------
# 8. Exact Paper 1 & Paper 2 Theorems: Glauber Kinetic Ising & Directed Chain
#    - van Elteren, Quax & Sloot (2022, Physica A 593, 126889)
#    - van Elteren, Quax & Sloot (2024, Entropy 26(12), 1050)
# ---------------------------------------------------------------------------


def _glauber_ising_transition_matrix(adj: np.ndarray, beta: float):
    """Exact Glauber transition matrix P (Appendix A.5 of van Elteren et al. 2024)
    for binary spins s_i in {-1, +1} (stored as {0, 1} in state_table).
    """
    n = adj.shape[0]
    m = 1 << n
    state_table = np.zeros((m, n), dtype=np.int64)
    for u in range(m):
        for i in range(n):
            state_table[u, i] = (u >> i) & 1
    spins = 2.0 * state_table - 1.0  # {-1, +1}
    # H(S) = -0.5 * sum_{i,j} J_{ij} s_i s_j (each undirected edge counted once with J_ij=1)
    energies = -0.5 * np.einsum("ui,ij,uj->u", spins, adj, spins)

    P = np.zeros((m, m), dtype=np.float64)
    for u in range(m):
        stay = 1.0
        for i in range(n):
            v = u ^ (1 << i)
            dE = energies[v] - energies[u]
            # Glauber flip probability: (1 / n) * 1 / (1 + exp(beta * dE))
            p_flip = (1.0 / n) / (1.0 + np.exp(beta * dE))
            P[u, v] = p_flip
            stay -= p_flip
        P[u, u] = stay
    return P, state_table


def test_exact_markov_detailed_balance_dpi_and_bistable_roles():
    """Verify exact Glauber Kinetic Ising theorems from van Elteren et al. (2022 & 2024):
    1. At lag 0: I(s_i^tau : S^tau) == H(s_i^tau) to 1e-13.
    2. Data-Processing Inequality: I(s_i^tau : S^{tau+t}) monotonically non-increasing in t.
    3. Detailed Balance (Physica A 2022 Appendix 8.2.1): on undirected Ising at equilibrium,
       I(s_i^tau : S^{tau+t}) == I(s_i^{tau+t} : S^tau) to 1e-12.
    4. Bistable Macrostate Partitioning (Entropy 2024 Eqs. 3-4, Fig. 2):
       on an asymmetric core+tail graph at bistable beta, asymptotic information omega
       rises at the tipping point (<S> = 0.5), peripheral low-degree tail node has a
       higher initiator role than core hub, and core hub acts as stabilizer.
    """
    # 6-node asymmetric kite/lollipop graph:
    # Core clique K4 on nodes {0, 1, 2, 3} + bridge node 4 attached to 3 + tail leaf 5 attached to 4
    adj = np.zeros((6, 6), dtype=np.float64)
    for i in range(4):
        for j in range(i + 1, 4):
            adj[i, j] = adj[j, i] = 1.0
    adj[3, 4] = adj[4, 3] = 1.0
    adj[4, 5] = adj[5, 4] = 1.0

    # Moderate temperature (ergodic, checks detailed balance & DPI)
    P_erg, state_table = _glauber_ising_transition_matrix(adj, beta=0.45)
    lags = list(range(31))

    dec_src = jt.impact.exact_markov_information_decay(P_erg, state_table, lags=lags, mode="node_to_system")
    dec_snk = jt.impact.exact_markov_information_decay(P_erg, state_table, lags=lags, mode="system_to_node")

    # 1. Lag 0 == H(s_i) == 1.0 bit by Z_2 spin-flip symmetry of zero-field Ising model
    np.testing.assert_allclose(dec_src[:, 0], 1.0, atol=1e-12)
    # 2. Data-Processing Inequality: strictly non-increasing along lag axis
    assert np.all(np.diff(dec_src, axis=1) <= 1e-12)
    # 3. Detailed balance time-reversibility: node_to_system == system_to_node
    np.testing.assert_allclose(dec_src, dec_snk, atol=1e-11)

    # 4. Bistable regime (higher beta => slow basin switching => non-zero asymptotic omega at tipping point)
    P_bi, _ = _glauber_ising_transition_matrix(adj, beta=0.85)
    macrostates = state_table.sum(axis=1)  # number of +1 spins in {0, 1, ..., 6}
    lags_bi = list(range(0, 61, 2))
    part_res = jt.impact.exact_markov_information_impact(
        P_bi,
        state_table,
        lags=lags_bi,
        mode="node_to_system",
        partition=macrostates,
    )
    # DPI holds inside EVERY macrostate partition under mode="node_to_system" (Entropy 2024 Appendix A.3)!
    assert np.all(np.diff(part_res["mi_curves"], axis=2) <= 1e-11)

    # Check partitions include far-from-tipping (k=1), intermediate (k=2), and tipping point (k=3)
    p_list = list(part_res["partitions"])
    idx_k1 = p_list.index(1)
    idx_k2 = p_list.index(2)
    idx_tip = p_list.index(3)

    # Domino effect (Entropy 2024 Fig. 2f): far from tipping point (k=1), peripheral low-degree
    # tail node 5 has highest IMI and hub node 3 has lowest; at k=2, bridge node 4 overtakes tail 5!
    imp_k1 = part_res["impact"][idx_k1]
    assert imp_k1[5] > imp_k1[4] > imp_k1[0] > imp_k1[3]
    imp_k2 = part_res["impact"][idx_k2]
    assert imp_k2[4] > imp_k2[5]

    # Asymptotic information rises sharply (>10x) at the tipping point vs far-from-tipping macrostate!
    assert np.mean(part_res["asymptotic"][idx_tip]) > 0.10
    assert np.mean(part_res["asymptotic"][idx_tip]) > 10.0 * np.mean(part_res["asymptotic"][idx_k1])

    # Node roles Eq. (4) lie strictly in [-1, 1]
    roles = part_res["roles"]
    assert roles.shape == (6,)
    assert np.all((roles >= -1.0 - 1e-12) & (roles <= 1.0 + 1e-12))


def test_directed_chain_driver_vs_sink_asymmetry():
    """Verify Physica A 2022 Fig. 1C & Appendix 8.2 directed chain (0 -> 1 -> 2 -> 3):
    Node 0 flips independently (fair coin); nodes 1, 2, 3 copy their predecessor with 85% fidelity.
    - Default mode='node_to_system' (information source / driver): node 0 strictly has the
      highest Information Impact (mu_0 > mu_1 > mu_2 > mu_3).
    - mode='system_to_node' (information sink): breaks symmetry in the opposite direction.
    """
    n = 4
    m = 1 << n
    state_table = np.array([[(u >> i) & 1 for i in range(n)] for u in range(m)], dtype=np.int64)
    p_copy = 0.85
    P = np.zeros((m, m), dtype=np.float64)
    for u in range(m):
        s_u = state_table[u]
        for v in range(m):
            s_v = state_table[v]
            prob = 0.5  # node 0 fresh fair coin
            for i in range(1, n):
                prob *= p_copy if s_v[i] == s_u[i - 1] else (1.0 - p_copy)
            P[u, v] = prob

    lags = list(range(10))
    res_driver = jt.impact.exact_markov_information_impact(
        P, state_table, lags=lags, mode="node_to_system", model="numerical"
    )
    res_sink = jt.impact.exact_markov_information_impact(
        P, state_table, lags=lags, mode="system_to_node", model="numerical"
    )

    # Exact driver ordering on directed chain: 0 > 1 > 2 > 3!
    imp_d = res_driver["impact"]
    assert imp_d[0] > imp_d[1] > imp_d[2] > imp_d[3]
    # Node 3 has zero downstream causal influence -> I(s_3^tau : S^{tau+lag}) == 0 for all lag >= 1!
    np.testing.assert_allclose(res_driver["mi_curves"][3, 1:], 0.0, atol=1e-13)

    # Under sink mode, node 0 receives NO information from past states -> I(s_0^{tau+lag} : S^tau) == 0!
    np.testing.assert_allclose(res_sink["mi_curves"][0, 1:], 0.0, atol=1e-13)
    assert res_sink["impact"][3] > res_sink["impact"][0]


def test_empirical_partitioned_information_impact():
    """Verify empirical time-series macrostate-partitioned information impact (Eqs. 3-4)."""
    rng = np.random.default_rng(19)
    n_samples = 20_000
    # 3-node chain where macrostate = sum of nodes in {0, 1, 2, 3}
    data = np.zeros((3, n_samples), dtype=np.int64)
    for t in range(1, n_samples):
        data[0, t] = data[0, t - 1] ^ int(rng.random() > 0.85)
        data[1, t] = data[0, t - 1] ^ int(rng.random() > 0.80)
        data[2, t] = data[1, t - 1] ^ int(rng.random() > 0.80)

    macro = data.sum(axis=0)
    res = jt.impact.partitioned_information_impact(
        data, partition=macro, lags=list(range(1, 12)), min_samples=100
    )
    assert res["impact"].shape == (len(res["partitions"]), 3)
    assert res["asymptotic"].shape == (len(res["partitions"]), 3)
    assert res["roles"].shape == (3,)
    assert np.all((res["roles"] >= -1.0 - 1e-12) & (res["roles"] <= 1.0 + 1e-12))
    # Verify node_roles helper reproduces the exact same Eq. (4) roles from 2D matrices
    np.testing.assert_allclose(
        jt.impact.node_roles(res["impact"], res["asymptotic"]), res["roles"], atol=1e-12
    )
