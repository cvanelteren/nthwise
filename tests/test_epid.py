"""
Tests for Embedding-based Partial Information Decomposition (ePID) via the
Agglomerative Conditional Information Bottleneck (ACIB), verified directly
against exact worked examples and consistency laws from:

- Hourican, C., Dignum, E., Quax, R., & Roy, D. (2026).
  Scalable partial information decomposition for symptom networks via
  supervised embeddings. arXiv:2609.13203.
"""

import numpy as np
import pytest
import jointly as jt


def _stylised_h(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Non-monotonic stylised mapping from Hourican et al. (2026) Appendix J:
    concentration X1 given sleep X3=x1 and stress X2=x2 on {0, 1, 2, 3, 4}.
    - If x1 in {0, 1, 2, 3}: output = x1
    - If x1 == 4: output = (0, 4, 3, 2, 1)[x2]
    """
    map_poor = np.array([0, 4, 3, 2, 1], dtype=np.int64)
    return np.where(x1 < 4, x1, map_poor[x2])


def test_appendix_j_stylised_symptom_triplet_exact():
    """Verify Hourican et al. (2026) Appendix J & Figure S18 exact values!

    Paper exact numbers under I_min:
      - Total MI:         ~2.16 bits (exact: H(X1) = 2.160964 bits!)
      - Unique (sleep):   ~71.5% (~1.54 bits)
      - Synergy:          ~21.1% (~0.46 bits)
      - Redundancy:       ~7.2%  (~0.155 bits)
      - Unique (stress):  ~0.1%  (~0.00 bits)
      - CMI(stress, conc | sleep) = 0.2 * log2(5) = 0.4644 bits (~0.470 in finite sample)
    """
    # Construct the exact 25-state uniform population distribution over (sleep, stress, conc)
    dist = {}
    for x_sleep in range(5):
        for x_stress in range(5):
            x_conc = int(_stylised_h(np.array([x_sleep]), np.array([x_stress]))[0])
            dist[(x_sleep, x_stress, x_conc)] = dist.get((x_sleep, x_stress, x_conc), 0.0) + 1.0 / 25.0

    # Exact discrete PID using Williams-Beer I_min
    _, pid = jt.discrete.partial_information_decomposition(
        inputs=(0, 1), target=(2,), joint_distribution=dist, redundancy_function="imin"
    )
    red = pid[((0,), (1,))]
    unq_sleep = pid[((0,),)]
    unq_stress = pid[((1,),)]
    syn = pid[((0, 1),)]
    total = red + unq_sleep + unq_stress + syn

    # Exact analytical values for this 5x5 deterministic table:
    # P(X1=k) = 6/25 for k=0,1,2,3 and 1/25 for k=4 -> H(X1) = 2.160964047 bits
    expected_total = -(4 * (6 / 25) * np.log2(6 / 25) + (1 / 25) * np.log2(1 / 25))
    assert abs(total - expected_total) < 1e-12
    # Check exact shares match Paper Appendix J (71.5% unq sleep, 21.1% syn, 7.2% red, 0% unq stress)
    assert abs(unq_sleep / total - 0.715) < 0.01
    assert abs(syn / total - 0.215) < 0.01
    assert abs(red / total - 0.070) < 0.01
    assert abs(unq_stress) < 1e-12

    # Now verify ePID on finite samples (N=25,000) reproduces the exact same decomposition!
    rng = np.random.default_rng(42)
    n = 25_000
    sleep = rng.integers(0, 5, size=n, dtype=np.int64)
    stress = rng.integers(0, 5, size=n, dtype=np.int64)
    conc = _stylised_h(sleep, stress)
    data = np.vstack([sleep, stress, conc])

    # Focal = stress (1), target = conc (2), remainder = {sleep (0)}
    ep = jt.epid.epid_pair(data, source_idx=1, target_idx=2, redundancy="imin", max_cardinality=5)
    assert abs(ep["total_mi"] - expected_total) < 0.02
    assert abs(ep["unique_remainder"] - unq_sleep) < 0.03
    assert abs(ep["synergistic"] - syn) < 0.03
    assert abs(ep["redundant"] - red) < 0.03
    assert ep["unique_source"] < 0.02
    # CMI(stress; conc | sleep) = 1/5 * log2(5) = 0.4643856 bits
    assert abs(ep["cmi"] - 0.2 * np.log2(5.0)) < 0.02
    # Target-entropy shares obey Eq. (6)
    assert abs(ep["shares"]["synergistic"] - ep["synergistic"] / ep["target_entropy"]) < 1e-12
    assert abs(ep["ncmi"] - ep["cmi"] / ep["target_entropy"]) < 0.01


def test_figure1_five_variable_toy_scm_exact_vs_epid():
    """Verify Hourican et al. (2026) Figure 1 & Figure 3 five-variable mixture SCM!

    X1, X2, W ~ Uniform{0, ..., 4} independent; X4 = X5 = W;
    X3 = h(X1, X2) w.p. 0.5 else X3 = W.
    Compare exact N=4 amalgamated ground-truth PID (Appendix B.6) against ePID
    for focal source X1 -> target X3!
    """
    # Exact population distribution over (X1, X2, X3, X4, X5) has only 5*5*5*2 = 250 support states!
    exact_dist = {}
    p_cell = 1.0 / (5 * 5 * 5 * 2)
    for x1 in range(5):
        for x2 in range(5):
            h12 = int(_stylised_h(np.array([x1]), np.array([x2]))[0])
            for w in range(5):
                # Branch 1: X3 = h(X1, X2)
                k1 = (x1, x2, h12, w, w)
                exact_dist[k1] = exact_dist.get(k1, 0.0) + p_cell
                # Branch 2: X3 = W
                k2 = (x1, x2, w, w, w)
                exact_dist[k2] = exact_dist.get(k2, 0.0) + p_cell

    # Exact N=4 multivariate PID (inputs=(0, 1, 3, 4), target=(2,)) under I_min
    _, pid4 = jt.discrete.partial_information_decomposition(
        inputs=(0, 1, 3, 4), target=(2,), joint_distribution=exact_dist, redundancy_function="imin"
    )
    # Amalgamate via Appendix B.6 with focal_idx=0 (representing X1)
    truth = jt.epid.amalgamate_multivariate_pid(pid4, focal_idx=0)

    # Check consistency laws of Appendix B.6 amalgamation:
    _, mi_x1_x3 = jt.discrete.mutual_information((0,), (2,), exact_dist)
    _, mi_rem_x3 = jt.discrete.mutual_information((1, 3, 4), (2,), exact_dist)
    _, mi_all_x3 = jt.discrete.mutual_information((0, 1, 3, 4), (2,), exact_dist)
    assert abs((truth["unique_source"] + truth["redundant"]) - mi_x1_x3) < 1e-11
    assert abs((truth["unique_remainder"] + truth["redundant"]) - mi_rem_x3) < 1e-11
    assert abs(sum(truth.values()) - mi_all_x3) < 1e-11
    # Verify qualitative structure from Figure 1d: synergy-dominant + nonzero redundancy
    assert truth["synergistic"] > 0.35
    assert truth["redundant"] > 0.25

    # Now sample 60,000 rows and run ePID with ACIB (focal=X1 (0), target=X3 (2))
    rng = np.random.default_rng(42)
    n = 60_000
    x1 = rng.integers(0, 5, size=n, dtype=np.int64)
    x2 = rng.integers(0, 5, size=n, dtype=np.int64)
    w = rng.integers(0, 5, size=n, dtype=np.int64)
    use_h = rng.random(n) < 0.5
    x3 = np.where(use_h, _stylised_h(x1, x2), w)
    data = np.vstack([x1, x2, x3, w, w])

    ep = jt.epid.epid_pair(
        data,
        source_idx=0,
        target_idx=2,
        redundancy="imin",
        k_max=12,
        k_min=2,
        alpha=0.5,
        loss_tol=0.05,
        max_cardinality=None,
    )
    # ACIB compresses the 25-state remainder {X2, X4, X5} down while preserving synergy & redundancy
    assert ep["k_realized"] <= 12
    assert ep["relative_cmi_loss"] <= 0.12
    # Total absolute error across all 4 atoms should be small!
    tae = (
        abs(ep["redundant"] - truth["redundant"])
        + abs(ep["unique_source"] - truth["unique_source"])
        + abs(ep["unique_remainder"] - truth["unique_remainder"])
        + abs(ep["synergistic"] - truth["synergistic"])
    )
    assert tae < 0.20, f"TAE too large: {tae:.4f}, ep={ep}, truth={truth}"
    # Duplicate X4 = X5 has zero CMI given rest (Figure 1c caption!) and pure redundancy (~0.575 bits)
    ep_dup = jt.epid.epid_pair(
        data, source_idx=3, target_idx=2, redundancy="mmi", max_cardinality=None
    )
    assert ep_dup["cmi"] < 1e-3
    assert ep_dup["redundant"] > 0.50
    assert ep_dup["unique_source"] < 1e-3


@pytest.mark.parametrize("redundancy", ["mmi", "imin", "irr", "ipm", "isx", "idep"])
def test_epid_consistency_laws_all_redundancy_measures(redundancy):
    """Verify exact PID consistency equations across every supported redundancy function."""
    rng = np.random.default_rng(101)
    n = 8_000
    x0 = rng.integers(0, 3, size=n, dtype=np.int64)
    x1 = rng.integers(0, 3, size=n, dtype=np.int64)
    x2 = (x0 + rng.integers(0, 2, size=n, dtype=np.int64)) % 3
    y = ((x0 + x1) % 3) * (rng.random(n) < 0.85) + x2 * (rng.random(n) >= 0.85)
    y = y.astype(np.int64) % 3
    data = np.vstack([x0, x1, x2, y])

    res = jt.epid.epid_pair(data, source_idx=0, target_idx=3, redundancy=redundancy)

    # Exact consistency: Red + Unq_source + Unq_remainder + Syn == total_mi
    atom_sum = res["redundant"] + res["unique_source"] + res["unique_remainder"] + res["synergistic"]
    assert abs(atom_sum - res["total_mi"]) < 1e-11

    # Exact marginal consistency against direct 2-var empirical MI on the capped variables
    s_cap = jt.epid.cap_cardinality(x0, 5)
    e_cap = jt.epid.cap_cardinality(res["embedding"], 5)
    y_cap = jt.epid.cap_cardinality(y, 5)
    dist_sey = jt.discrete.utils.construct_joint_distribution(np.vstack([s_cap, e_cap, y_cap]))
    _, mi_sy = jt.discrete.mutual_information((0,), (2,), dist_sey)
    _, mi_ey = jt.discrete.mutual_information((1,), (2,), dist_sey)
    _, mi_sey = jt.discrete.mutual_information((0, 1), (2,), dist_sey)

    assert abs((res["redundant"] + res["unique_source"]) - mi_sy) < 1e-11
    assert abs((res["redundant"] + res["unique_remainder"]) - mi_ey) < 1e-11
    assert abs(res["total_mi"] - mi_sey) < 1e-11

    # Non-negativity for all non-negative PID measures (mmi, imin, irr, idep)
    if redundancy in {"mmi", "imin", "irr", "idep"}:
        assert res["redundant"] >= -1e-12
        assert res["unique_source"] >= -1e-12
        assert res["unique_remainder"] >= -1e-12
        assert res["synergistic"] >= -1e-12


def test_epid_network_parallel_determinism_and_context_cap():
    """Verify full p*(p-1) ePID network matrices, determinism, and max_remainder_vars cap."""
    rng = np.random.default_rng(77)
    n = 5_000
    # 6-variable network:
    # (0, 1, 2): redundant triad driven by latent Z (noisy copies)
    # (3, 4, 5): synergistic XOR triad (5 = 3 ^ 4)
    z = rng.integers(0, 2, size=n, dtype=np.int64)
    x0 = z ^ (rng.random(n) < 0.08).astype(np.int64)
    x1 = z ^ (rng.random(n) < 0.08).astype(np.int64)
    x2 = z ^ (rng.random(n) < 0.08).astype(np.int64)
    x3 = rng.integers(0, 2, size=n, dtype=np.int64)
    x4 = rng.integers(0, 2, size=n, dtype=np.int64)
    x5 = x3 ^ x4
    data = np.vstack([x0, x1, x2, x3, x4, x5])

    net1 = jt.epid.epid_network(data, redundancy="mmi")
    net2 = jt.epid.epid_network(data, redundancy="mmi")

    for key in ("redundant", "unique_source", "unique_remainder", "synergistic", "total_mi", "cmi", "ncmi"):
        assert net1[key].shape == (6, 6)
        np.testing.assert_allclose(np.diag(net1[key]), 0.0, atol=1e-15)
        # ACIB is strictly deterministic given the data
        np.testing.assert_allclose(net1[key], net2[key], atol=1e-15)

    # Redundant triad: edges 0->2 and 1->2 are strongly redundancy-dominated
    assert net1["redundant"][0, 2] > 0.35
    assert net1["redundant"][0, 2] > 3.0 * net1["synergistic"][0, 2]

    # Synergistic triad: edges 3->5 and 4->5 are synergy-dominated (~1 bit)
    assert net1["synergistic"][3, 5] > 0.90
    assert net1["synergistic"][4, 5] > 0.90
    assert net1["redundant"][3, 5] < 0.05

    # Bounded remainder context (paper's nsources protocol)
    net_cap = jt.epid.epid_network(data, max_remainder_vars=3, redundancy="mmi")
    assert net_cap["synergistic"].shape == (6, 6)
    assert net_cap["redundant"][0, 2] > 0.35


def test_cap_cardinality_behavior():
    vals = np.array([10, 10, 10, 10, 20, 20, 20, 30, 30, 40, 50, 60], dtype=np.int64)
    capped = jt.epid.cap_cardinality(vals, max_cardinality=4)
    assert len(np.unique(capped)) == 4
    # Top 3 values (10, 20, 30) keep distinct labels; 40, 50, 60 pool into one label
    assert capped[9] == capped[10] == capped[11]
    assert len({capped[0], capped[4], capped[7], capped[9]}) == 4
