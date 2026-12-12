"""
Head-to-head comparison tests between upstream Python `syntropy`
(https://github.com/thosvarley/syntropy) and Rust-backed `nthwise`.
"""

from __future__ import annotations

import importlib.metadata as _im
import os
import pathlib
import sys
import types
import numpy as np
import pytest

import nthwise as rs
import nthwise.discrete.distributions as rs_dd
import nthwise.discrete.estimators as rs_est
import nthwise.discrete.temporal as rs_dt
import nthwise.discrete.alpha_synergy as rs_da
import nthwise.discrete.optimization as rs_do
import nthwise.gaussian.utils as rs_gu
import nthwise.gaussian.temporal as rs_gt
import nthwise.gaussian.multivariate_mi as rs_gm

UPSTREAM_DIR_ENV = os.environ.get("SYNTROPY_UPSTREAM_DIR")


def _load_upstream_syntropy() -> types.ModuleType:
    """Import upstream pure-Python syntropy alongside nthwise.

    Uses `SYNTROPY_UPSTREAM_DIR` if set (pointing at a checkout of
    thosvarley/syntropy), or an installed `syntropyx` package otherwise.
    """
    if UPSTREAM_DIR_ENV:
        upstream_dir = pathlib.Path(UPSTREAM_DIR_ENV)
        if not (upstream_dir / "syntropy" / "__init__.py").exists():
            pytest.skip(f"Upstream syntropy repo not found at {upstream_dir}")
        if str(upstream_dir) not in sys.path:
            sys.path.insert(0, str(upstream_dir))

    orig_version = _im.version

    def _patched_version(name: str) -> str:
        if name == "syntropyx":
            try:
                return orig_version(name)
            except _im.PackageNotFoundError:
                return "0.0.0-upstream"
        return orig_version(name)

    _im.version = _patched_version
    try:
        try:
            import syntropy as up
        except ImportError:
            pytest.skip(
                "Upstream syntropy not installed (install `syntropyx` or set SYNTROPY_UPSTREAM_DIR)"
            )

        submods = [
            "syntropy.utils",
            "syntropy.lattices",
            "syntropy.lattices.utils",
            "syntropy.lattices.mobius_inversion",
            "syntropy.lattices.product_lattice",
            "syntropy.discrete",
            "syntropy.discrete.distributions",
            "syntropy.discrete.shannon",
            "syntropy.discrete.multivariate_mi",
            "syntropy.discrete.optimization",
            "syntropy.discrete.decompositions",
            "syntropy.discrete.alpha_synergy",
            "syntropy.discrete.temporal",
            "syntropy.discrete.estimators",
            "syntropy.discrete.utils",
            "syntropy.gaussian",
            "syntropy.gaussian.utils",
            "syntropy.gaussian.shannon",
            "syntropy.gaussian.multivariate_mi",
            "syntropy.gaussian.decompositions",
            "syntropy.gaussian.temporal",
            "syntropy.gaussian.optimization",
            "syntropy.knn",
            "syntropy.knn.utils",
            "syntropy.knn.shannon",
            "syntropy.knn.multivariate_mi",
            "syntropy.knn.temporal",
            "syntropy.mixed",
            "syntropy.mixed.shannon",
        ]
        for sm in submods:
            __import__(sm)
        up.discrete.estimators = sys.modules["syntropy.discrete.estimators"]
        up.discrete.temporal = sys.modules["syntropy.discrete.temporal"]
        up.discrete.alpha_synergy = sys.modules["syntropy.discrete.alpha_synergy"]
        up.discrete.optimization = sys.modules["syntropy.discrete.optimization"]
        up.gaussian.utils = sys.modules["syntropy.gaussian.utils"]
        up.gaussian.temporal = sys.modules["syntropy.gaussian.temporal"]
        up.gaussian.multivariate_mi = sys.modules["syntropy.gaussian.multivariate_mi"]
        return up
    finally:
        _im.version = orig_version


@pytest.fixture(scope="module")
def up():
    return _load_upstream_syntropy()


def _assert_dict_close(a: dict, b: dict, atol: float = 1e-7) -> None:
    assert set(a.keys()) == set(b.keys())
    for k in a:
        va, vb = a[k], b[k]
        if isinstance(va, dict):
            _assert_dict_close(va, vb, atol=atol)
        elif isinstance(va, np.ndarray):
            assert np.allclose(va, vb, atol=atol), f"Mismatch at {k}"
        else:
            assert va == pytest.approx(vb, abs=atol), f"Mismatch at {k}: {va} vs {vb}"


# =========================================================================
# 1. Lattices: exact graph isomorphism vs all 6 upstream .pickle lattices
# =========================================================================


@pytest.mark.parametrize(
    "num_inputs,num_targets",
    [(2, 1), (3, 1), (4, 1), (2, 2), (3, 2), (3, 3)],
)
def test_compare_lattices_exact(up, num_inputs, num_targets):
    g_rs = rs.lattices.load_lattice(num_inputs=num_inputs, num_target=num_targets)
    g_up = up.lattices.load_lattice(num_inputs=num_inputs, num_target=num_targets)

    assert set(g_rs.nodes()) == set(g_up.nodes())
    assert set(g_rs.edges()) == set(g_up.edges())
    for node in g_up.nodes():
        assert g_rs.nodes[node]["top"] == g_up.nodes[node]["top"]
        assert g_rs.nodes[node]["bottom"] == g_up.nodes[node]["bottom"]
        assert g_rs.nodes[node]["distance_from_top"] == g_up.nodes[node]["distance_from_top"]
        assert set(g_rs.nodes[node]["descendants"]) == set(g_up.nodes[node]["descendants"])


# =========================================================================
# 2. Discrete module side-by-side comparison
# =========================================================================


def test_compare_discrete_shannon_and_multivariate(up):
    dists = [
        rs_dd.GIANT_BIT,
        rs_dd.XOR_DIST,
        rs_dd.SUMMED_DICE,
        rs_dd.RANDOM_DIST_3,
        rs_dd.RANDOM_DIST_4,
        rs_dd.ONE_HOT_3_DIST,
    ]
    for d in dists:
        ptw_rs, avg_rs = rs.discrete.shannon_entropy(d)
        ptw_up, avg_up = up.discrete.shannon.shannon_entropy(d)
        assert avg_rs == pytest.approx(avg_up, abs=1e-10)
        _assert_dict_close(ptw_rs, ptw_up, atol=1e-10)

        for fn_name in [
            "total_correlation",
            "dual_total_correlation",
            "s_information",
            "o_information",
            "description_complexity",
            "co_information",
        ]:
            ptw_rs, avg_rs = getattr(rs.discrete.multivariate_mi, fn_name)(d)
            ptw_up, avg_up = getattr(up.discrete.multivariate_mi, fn_name)(d)
            assert avg_rs == pytest.approx(avg_up, abs=1e-10)
            _assert_dict_close(ptw_rs, ptw_up, atol=1e-10)

    for d in [rs_dd.XOR_DIST, rs_dd.SUMMED_DICE, rs_dd.RANDOM_DIST_3]:
        p1, a1 = rs.discrete.conditional_entropy((0,), (1, 2), d)
        p2, a2 = up.discrete.conditional_entropy((0,), (1, 2), d)
        assert a1 == pytest.approx(a2, abs=1e-10)
        _assert_dict_close(p1, p2, atol=1e-10)

        p1, a1 = rs.discrete.mutual_information((0, 1), (2,), d)
        p2, a2 = up.discrete.mutual_information((0, 1), (2,), d)
        assert a1 == pytest.approx(a2, abs=1e-10)
        _assert_dict_close(p1, p2, atol=1e-10)

        p1, a1 = rs.discrete.conditional_mutual_information((0,), (1,), (2,), d)
        p2, a2 = up.discrete.conditional_mutual_information((0,), (1,), (2,), d)
        assert a1 == pytest.approx(a2, abs=1e-10)
        _assert_dict_close(p1, p2, atol=1e-10)

    maxent_rs = rs_do.constrained_maximum_entropy_distributions(rs_dd.RANDOM_DIST_4, order=2)
    maxent_up = up.discrete.optimization.constrained_maximum_entropy_distributions(
        rs_dd.RANDOM_DIST_4, order=2
    )
    _assert_dict_close(maxent_rs, maxent_up, atol=1e-6)

    _, a1 = rs.discrete.kullback_leibler_divergence(rs_dd.RANDOM_DIST_4, maxent_rs)
    _, a2 = up.discrete.kullback_leibler_divergence(rs_dd.RANDOM_DIST_4, maxent_up)
    assert a1 == pytest.approx(a2, abs=1e-6)

    ci_rs = rs.discrete.connected_information(rs_dd.RANDOM_DIST_4)
    ci_up = up.discrete.connected_information(rs_dd.RANDOM_DIST_4)
    assert np.allclose(ci_rs, ci_up, atol=1e-5)

    assert rs.discrete.tse_complexity(rs_dd.XOR_DIST, 50) == pytest.approx(
        up.discrete.tse_complexity(rs_dd.XOR_DIST, 50), abs=1e-10
    )


def test_compare_discrete_decompositions(up):
    for red in ("hmin", "hsx"):
        for d in (rs_dd.XOR_DIST, rs_dd.RANDOM_DIST_3):
            p1, a1 = rs.discrete.partial_entropy_decomposition(d, red)
            p2, a2 = up.discrete.partial_entropy_decomposition(d, red)
            _assert_dict_close(a1, a2, atol=1e-10)
            _assert_dict_close(p1, p2, atol=1e-10)

    for red in ("mmi", "ipm", "isx"):
        for d in (rs_dd.XOR_DIST, rs_dd.RDNERR_DIST, rs_dd.RANDOM_DIST_3):
            p1, a1 = rs.discrete.partial_information_decomposition((0, 1), (2,), d, red)
            p2, a2 = up.discrete.partial_information_decomposition((0, 1), (2,), d, red)
            _assert_dict_close(a1, a2, atol=1e-10)
            if p2 is not None:
                _assert_dict_close(p1, p2, atol=1e-10)

    maxent = rs_do.constrained_maximum_entropy_distributions(rs_dd.XOR_DIST, order=1)
    for red in ("hmin", "hsx"):
        p1, a1 = rs.discrete.generalized_information_decomposition(rs_dd.XOR_DIST, maxent, red)
        p2, a2 = up.discrete.generalized_information_decomposition(rs_dd.XOR_DIST, maxent, red)
        _assert_dict_close(a1, a2, atol=1e-9)
        _assert_dict_close(p1, p2, atol=1e-9)

    for red in ("mmi", "ipm", "isx"):
        p1, a1 = rs.discrete.integrated_information_decomposition(
            (0, 1), (2, 3), rs_dd.RANDOM_DIST_4, red
        )
        p2, a2 = up.discrete.integrated_information_decomposition(
            (0, 1), (2, 3), rs_dd.RANDOM_DIST_4, red
        )
        _assert_dict_close(a1, a2, atol=1e-10)
        if p2 is not None:
            _assert_dict_close(p1, p2, atol=1e-10)


def test_compare_discrete_alpha_synergy_temporal_and_estimators(up):
    for defn in ("min", "max", "avg"):
        s1 = rs_da.partial_entropy_spectra(rs_dd.RANDOM_DIST_3, definition=defn)
        s2 = up.discrete.alpha_synergy.partial_entropy_spectra(
            rs_dd.RANDOM_DIST_3, definition=defn
        )
        _assert_dict_close(s1, s2, atol=1e-10)

        t1 = rs_da.partial_total_correlation_spectra(rs_dd.RANDOM_DIST_3, definition=defn)
        t2 = up.discrete.alpha_synergy.partial_total_correlation_spectra(
            rs_dd.RANDOM_DIST_3, definition=defn
        )
        _assert_dict_close(t1, t2, atol=1e-10)

        i1 = rs_da.partial_information_spectra((0, 1), (2,), rs_dd.RANDOM_DIST_3, definition=defn)
        i2 = up.discrete.alpha_synergy.partial_information_spectra(
            (0, 1), (2,), rs_dd.RANDOM_DIST_3, definition=defn
        )
        assert np.allclose(i1, i2, atol=1e-10)

    rng = np.random.default_rng(42)
    seq = rng.integers(0, 3, size=(3, 600))
    assert rs.discrete.lempel_ziv_complexity(seq[0]) == pytest.approx(
        up.discrete.lempel_ziv_complexity(seq[0]), abs=1e-10
    )
    assert rs.discrete.lempel_ziv_mutual_information(seq[0], seq[1]) == pytest.approx(
        up.discrete.lempel_ziv_mutual_information(seq[0], seq[1]), abs=1e-10
    )
    assert rs_dt.conditional_lempel_ziv_complexity(seq[0], seq[1]) == pytest.approx(
        up.discrete.temporal.conditional_lempel_ziv_complexity(seq[0], seq[1]), abs=1e-10
    )
    assert rs.discrete.lempel_ziv_total_correlation(seq) == pytest.approx(
        up.discrete.lempel_ziv_total_correlation(seq), abs=1e-10
    )
    assert rs_dt.cross_lempel_ziv_complexity(seq[0], seq[1], method="syntropy") == pytest.approx(
        up.discrete.temporal.cross_lempel_ziv_complexity(seq[0], seq[1]), abs=1e-10
    )
    lztc = rs_dt.lempel_ziv_total_correlation(seq)
    lzdtc = rs_dt.lempel_ziv_dual_total_correlation(seq)
    assert rs_dt.lempel_ziv_s_information(seq) == pytest.approx(lztc + lzdtc, abs=1e-10)
    assert rs_dt.lempel_ziv_o_information(seq) == pytest.approx(lztc - lzdtc, abs=1e-10)

    est_data = rng.integers(0, 5, size=(2, 400))
    for fn in (
        "miller_madow_entropy",
        "dirichlet_entropy",
    ):
        assert getattr(rs_est, fn)(est_data) == pytest.approx(
            getattr(up.discrete.estimators, fn)(est_data), abs=1e-9
        )

    # Syntropy f6ca750 uses the fixed-N Grassberger estimator (note 14).
    # Its Chao-Shen estimate stops before the inclusion-probability correction.
    for data in (est_data, np.array([[0, 0, 0, 1, 1, 2, 3]])):
        n = data.shape[1]
        counts = np.unique(data, axis=1, return_counts=True)[1]
        q = (1 - np.count_nonzero(counts == 1) / n) * counts / n
        assert rs_est.grassberger_entropy(data) == pytest.approx(
            up.discrete.estimators.grassberger_entropy(data),
            abs=1e-12,
        )
        correction = -(q * np.log(q) * (1-q)**n / (1-(1-q)**n)).sum()
        assert rs_est.chao_shen_entropy(data) == pytest.approx(
            up.discrete.estimators.chao_shen_entropy(data) + correction, abs=1e-12,
        )

    assert rs_est.panzeri_treves_mutual_information((0,), (1,), est_data) == pytest.approx(
        up.discrete.estimators.panzeri_treves_mutual_information((0,), (1,), est_data),
        abs=1e-9,
    )


# =========================================================================
# 3. Gaussian module side-by-side comparison
# =========================================================================


def test_compare_gaussian_all_upstream(up):
    rng = np.random.default_rng(123)
    A = rng.normal(size=(5, 5))
    cov = A @ A.T + 2.0 * np.eye(5)
    data = rng.multivariate_normal(np.zeros(5), cov, size=2000).T
    emp_cov = np.cov(data, ddof=0)

    assert rs.gaussian.differential_entropy(emp_cov) == pytest.approx(
        up.gaussian.differential_entropy(emp_cov), abs=1e-9
    )
    assert np.allclose(
        rs.gaussian.local_differential_entropy(data, emp_cov),
        up.gaussian.local_differential_entropy(data, emp_cov),
        atol=1e-8,
    )
    assert rs.gaussian.conditional_entropy((0, 1), (2, 3), emp_cov) == pytest.approx(
        up.gaussian.conditional_entropy((0, 1), (2, 3), emp_cov), abs=1e-9
    )
    assert np.allclose(
        rs.gaussian.local_conditional_entropy((0, 1), (2, 3), data, emp_cov),
        up.gaussian.local_conditional_entropy((0, 1), (2, 3), data, emp_cov),
        atol=1e-8,
    )
    assert rs.gaussian.mutual_information((0, 1), (2, 3), emp_cov) == pytest.approx(
        up.gaussian.mutual_information((0, 1), (2, 3), emp_cov), abs=1e-9
    )
    assert np.allclose(
        rs.gaussian.local_mutual_information((0, 1), (2, 3), data, emp_cov),
        up.gaussian.local_mutual_information((0, 1), (2, 3), data, emp_cov),
        atol=1e-8,
    )
    assert rs.gaussian.conditional_mutual_information(
        (0,), (1,), (2, 3), emp_cov
    ) == pytest.approx(
        up.gaussian.conditional_mutual_information((0,), (1,), (2, 3), emp_cov),
        abs=1e-9,
    )
    assert np.allclose(
        rs.gaussian.local_conditional_mutual_information((0,), (1,), (2, 3), data, emp_cov),
        up.gaussian.local_conditional_mutual_information((0,), (1,), (2, 3), data, emp_cov),
        atol=1e-8,
    )
    cov_q = np.eye(5) * 1.5
    assert rs.gaussian.kullback_leibler_divergence(emp_cov, cov_q) == pytest.approx(
        up.gaussian.kullback_leibler_divergence(emp_cov, cov_q), abs=1e-9
    )
    assert np.allclose(
        rs.gaussian.local_kullback_leibler_divergence(emp_cov, cov_q, data),
        up.gaussian.local_kullback_leibler_divergence(emp_cov, cov_q, data),
        atol=1e-8,
    )

    all_idxs = (0, 1, 2, 3, 4)
    for fn in (
        "total_correlation",
        "dual_total_correlation",
        "s_information",
        "o_information",
        "description_complexity",
        "co_information",
    ):
        assert getattr(rs_gm, fn)(emp_cov, all_idxs) == pytest.approx(
            getattr(up.gaussian.multivariate_mi, fn)(emp_cov, all_idxs), abs=1e-8
        )
        assert np.allclose(
            getattr(rs_gm, f"local_{fn}")(data, emp_cov, all_idxs),
            getattr(up.gaussian.multivariate_mi, f"local_{fn}")(data, emp_cov, all_idxs),
            atol=1e-8,
        )

    # Verify our bugfix vs upstream gaussian.total_correlation(cov, idxs) bug
    sub_idxs = (0, 1, 2)
    sub_cov = emp_cov[np.ix_(sub_idxs, sub_idxs)]
    assert rs.gaussian.total_correlation(emp_cov, idxs=sub_idxs) == pytest.approx(
        rs.gaussian.total_correlation(sub_cov), abs=1e-12
    )
    assert rs.gaussian.total_correlation(sub_cov) == pytest.approx(
        up.gaussian.total_correlation(sub_cov), abs=1e-9
    )

    # Decompositions
    p1, a1 = rs.gaussian.partial_entropy_decomposition(data, (0, 1, 2), emp_cov)
    p2, a2 = up.gaussian.partial_entropy_decomposition(data, (0, 1, 2), emp_cov)
    _assert_dict_close(a1, a2, atol=1e-8)
    _assert_dict_close(p1, p2, atol=1e-8)

    a1 = rs.gaussian.partial_information_decomposition((0, 1), (2,), data, emp_cov, "mmi")
    a2 = up.gaussian.partial_information_decomposition((0, 1), (2,), data, emp_cov, "mmi")
    _assert_dict_close(a1, a2, atol=1e-8)

    p1, a1 = rs.gaussian.partial_information_decomposition((0, 1), (2,), data, emp_cov, "ipm")
    p2, a2 = up.gaussian.partial_information_decomposition((0, 1), (2,), data, emp_cov, "ipm")
    _assert_dict_close(a1, a2, atol=1e-8)
    _assert_dict_close(p1, p2, atol=1e-8)

    p1, a1 = rs.gaussian.generalized_information_decomposition(
        (0, 1, 2), data[:3, :], emp_cov[:3, :3], np.eye(3)
    )
    p2, a2 = up.gaussian.generalized_information_decomposition(
        (0, 1, 2), data[:3, :], emp_cov[:3, :3], np.eye(3)
    )
    _assert_dict_close(a1, a2, atol=1e-8)

    a1 = rs.gaussian.integrated_information_decomposition((0, 1), (2, 3), data, emp_cov, "mmi")
    a2 = up.gaussian.integrated_information_decomposition((0, 1), (2, 3), data, emp_cov, "mmi")
    _assert_dict_close(a1, a2, atol=1e-8)

    p1, a1 = rs.gaussian.integrated_information_decomposition((0, 1), (2, 3), data, emp_cov, "ipm")
    p2, a2 = up.gaussian.integrated_information_decomposition((0, 1), (2, 3), data, emp_cov, "ipm")
    _assert_dict_close(a1, a2, atol=1e-8)

    id1 = rs.gaussian.idep_partial_information_decomposition(((0, 1), (2,)), (3, 4), emp_cov)
    id2 = up.gaussian.idep_partial_information_decomposition(((0, 1), (2,)), (3, 4), emp_cov)
    _assert_dict_close(id1, id2, atol=1e-9)

    z1, r1 = rs_gu.copula_transform(data)
    z2, r2 = up.gaussian.utils.copula_transform(data)
    assert np.allclose(z1, z2, atol=1e-7)
    assert np.allclose(r1, r2, atol=1e-7)

    # Spectral rates (Welch CSD)
    ts = rng.multivariate_normal(np.zeros(3), emp_cov[:3, :3], size=50_000).T
    s1, w1 = rs_gt.construct_csd_tensor((0, 1, 2), ts, nperseg=512)
    s2, w2 = up.gaussian.temporal.construct_csd_tensor((0, 1, 2), ts, nperseg=512)
    assert np.allclose(w1, w2, atol=1e-12)
    assert np.allclose(s1, s2, atol=1e-9)

    for fn in (
        "differential_entropy_rate",
        "total_correlation_rate",
        "dual_total_correlation_rate",
        "s_information_rate",
        "o_information_rate",
    ):
        # Compare spectra directly. On the periodic, half-open FFT grid the
        # integral includes the interval from the last bin to the first.
        p_rs, r_rs = getattr(rs_gt, fn)((0, 1, 2), ts, nperseg=512)
        p_up, _ = getattr(up.gaussian.temporal, fn)((0, 1, 2), ts, nperseg=512)
        assert np.allclose(p_rs, p_up, atol=1e-8)
        assert r_rs == pytest.approx(np.real(p_up).mean(), abs=1e-8)

    p_rs, mir_rs = rs_gt.mutual_information_rate((0,), (1,), ts, nperseg=512)
    p_up, _ = up.gaussian.temporal.mutual_information_rate((0,), (1,), ts, nperseg=512)
    assert np.allclose(p_rs, p_up, atol=1e-8)
    assert mir_rs == pytest.approx(np.real(p_up).mean(), abs=1e-8)


# =========================================================================
# 4. KNN module side-by-side comparison
# =========================================================================


def test_compare_knn_all_upstream(up):
    rng = np.random.default_rng(99)
    cov = np.array([[1.0, 0.6, 0.3], [0.6, 1.0, 0.5], [0.3, 0.5, 1.0]])
    data = rng.multivariate_normal(np.zeros(3), cov, size=4000).T
    prior = rng.standard_normal((3, 4000))

    p1, a1 = rs.knn.differential_entropy(data, k=5)
    p2, a2 = up.knn.differential_entropy(data, k=5)
    assert a1 == pytest.approx(a2, abs=1e-9)
    assert np.allclose(p1, p2, atol=1e-9)

    for alg in (1, 2):
        p1, a1 = rs.knn.mutual_information((0,), (1,), k=5, data=data, algorithm=alg)
        p2, a2 = up.knn.mutual_information((0,), (1,), k=5, data=data, algorithm=alg)
        assert a1 == pytest.approx(a2, abs=1e-9)
        assert np.allclose(p1, p2, atol=1e-9)

    p1, a1 = rs.knn.conditional_mutual_information((0,), (1,), (2,), k=5, data=data)
    p2, a2 = up.knn.conditional_mutual_information((0,), (1,), (2,), k=5, data=data)
    assert a1 == pytest.approx(a2, abs=1e-9)
    assert np.allclose(p1, p2, atol=1e-9)

    p1, a1 = rs.knn.kullback_leibler_divergence(data, prior, k=5)
    p2, a2 = up.knn.kullback_leibler_divergence(data, prior, k=5)
    assert a1 == pytest.approx(a2, abs=1e-9)
    assert np.allclose(p1, p2, atol=1e-9)

    for fn in ("total_correlation", "dual_total_correlation", "s_information", "o_information"):
        p1, a1 = getattr(rs.knn, fn)(data, k=5)
        p2, a2 = getattr(up.knn, fn)(data, k=5)
        assert a1 == pytest.approx(a2, abs=1e-9)
        assert np.allclose(p1, p2, atol=1e-9)

    assert rs.knn.sample_entropy((0,), data, m=2, r=0.2) == pytest.approx(
        up.knn.sample_entropy((0,), data, m=2, r=0.2), abs=1e-9
    )
    assert rs.knn.cross_sample_entropy((0,), (1,), data, m=2, r=0.2) == pytest.approx(
        up.knn.cross_sample_entropy((0,), (1,), data, m=2, r=0.2), abs=1e-9
    )


# =========================================================================
# 5. Mixed module side-by-side comparison
# =========================================================================


@pytest.mark.parametrize("cont_est", ["gaussian", "knn"])
def test_compare_mixed_all_upstream(up, cont_est):
    rng = np.random.default_rng(7)
    n = 5000
    d = rng.integers(0, 3, size=(1, n))
    c = np.vstack(
        [
            d[0] * 1.2 + rng.standard_normal(n),
            -0.5 * d[0] + 0.8 * rng.standard_normal(n),
        ]
    )

    p1, a1 = rs.mixed.shannon_entropy(d, c, continuous_estimator=cont_est, k=5)
    p2, a2 = up.mixed.shannon_entropy(d, c, continuous_estimator=cont_est, k=5)
    assert a1 == pytest.approx(a2, abs=1e-8)
    assert np.allclose(p1, p2, atol=1e-8)

    for cond in ("discrete", "continuous"):
        p1, a1 = rs.mixed.conditional_entropy(
            d, c, conditional=cond, continuous_estimator=cont_est, k=5
        )
        p2, a2 = up.mixed.conditional_entropy(
            d, c, conditional=cond, continuous_estimator=cont_est, k=5
        )
        assert a1 == pytest.approx(a2, abs=1e-8)
        assert np.allclose(p1, p2, atol=1e-8)

    p1, a1 = rs.mixed.mutual_information(d, c, continuous_estimator=cont_est, k=5)
    p2, a2 = up.mixed.mutual_information(d, c, continuous_estimator=cont_est, k=5)
    assert a1 == pytest.approx(a2, abs=1e-8)
    assert np.allclose(p1, p2, atol=1e-8)
