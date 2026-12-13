"""Check cumulative redundancies at every node using the antichain definition."""

from functools import lru_cache
from itertools import combinations, product

import numpy as np
import pytest
from nthwise import discrete, gaussian, knn, mixed, neural
from nthwise.discrete import decompositions as dec
from nthwise.gaussian import decompositions as normal
from nthwise.lattices import construct_product_lattice, load_lattice, mobius_inversion
from numpy.testing import assert_allclose


def below(a, b):
    return all(any(set(s) <= set(t) for s in a) for t in b)


def precedes(a, b, double):
    return below(a[0], b[0]) and below(a[1], b[1]) if double else below(a, b)


def check_atoms(local, mean, keys, prob, reference, double=False):
    for node in mean:
        down = [a for a in mean if precedes(a, node, double)]
        ref = reference(node)
        if local is not None:
            measured = [sum(local[key][a] for a in down) for key in keys]
            assert_allclose(measured, ref, atol=1e-12)
            ref = prob @ ref
        assert sum(mean[a] for a in down) == pytest.approx(ref, abs=1e-12)


def law(dim, seed=7):
    states = list(product(("red", "blue"), repeat=dim))
    p = np.random.default_rng(seed).dirichlet(np.ones(len(states)))
    return dict(zip(states, p))


def event_information(p):
    """Masks for the event that the selected coordinates match each observation."""
    x = np.asarray(list(p))
    w = np.array(list(p.values()))

    @lru_cache(None)
    def event(s):
        return (x[:, None, s] == x[None, :, s]).all(axis=2)

    def surprisal(atom, shared):
        masks = [event(s) for s in atom]
        if shared:
            return -np.log2(np.logical_or.reduce(masks) @ w)
        return np.min([-np.log2(mask @ w) for mask in masks], axis=0)

    @lru_cache(None)
    def local_mi(a, b):
        joint = (event(a) & event(b)) @ w
        return np.log2(joint / ((event(a) @ w) * (event(b) @ w)))

    def redundancy(a, b, kind):
        if kind == "mmi":
            return min(w @ local_mi(s, t) for s in a for t in b)
        if kind == "imin":
            target = event(b[0]) * w
            cond = target / target.sum(axis=1, keepdims=True)
            return w @ np.min([cond @ local_mi(s, b[0]) for s in a], axis=0)
        joint = tuple(s + t for s in a for t in b)
        sx = kind == "isx"
        return surprisal(a, sx) + surprisal(b, sx) - surprisal(joint, sx)

    return surprisal, redundancy


@pytest.mark.parametrize("kind", ["hmin", "hsx"])
def test_every_ped_and_gid_node(kind):
    p, q = law(3), law(3, seed=11)
    hp, _ = event_information(p)
    hq, _ = event_information(q)
    local, mean = discrete.partial_entropy_decomposition(p, kind)
    assert len(mean) == 18
    check_atoms(
        local, mean, list(p), np.array(list(p.values())), lambda a: hp(a, kind == "hsx")
    )
    local, mean = discrete.generalized_information_decomposition(p, q, kind)
    check_atoms(
        local,
        mean,
        list(p),
        np.array(list(p.values())),
        lambda a: hq(a, kind == "hsx") - hp(a, kind == "hsx"),
    )


@pytest.mark.parametrize(
    "double,kind",
    [(False, "imin")] + list(product([False, True], ["mmi", "ipm", "isx"])),
)
def test_every_pid_and_phiid_node_with_grouped_target(double, kind):
    p = law(5)
    x, y = (4, 0, 2), (3, 1)
    _, redundancy = event_information(p)
    fn = (
        discrete.integrated_information_decomposition
        if double
        else discrete.partial_information_decomposition
    )
    local, mean = fn(x, y, p, kind)
    assert len(mean) == (72 if double else 18)
    assert (local is None) == (kind in ("mmi", "imin"))

    def reference(node):
        left, right = node if double else (node, ((0, 1),))
        a = tuple(tuple(x[i] for i in s) for s in left)
        b = tuple(tuple(y[i] for i in s) for s in right)
        return redundancy(a, b, kind)

    keys = [(tuple(row[i] for i in x), tuple(row[i] for i in y)) for row in p]
    check_atoms(local, mean, keys, np.array(list(p.values())), reference, double)
    if kind == "mmi":
        for node in mean:
            total = dec.mmi_discrete_redundancy(
                node, x, y, p, single_target_flag=not double
            )
            assert total == pytest.approx(reference(node), abs=1e-12)
    if local is not None:
        helper = (
            dec.ipm_discrete_redundancy
            if kind == "ipm"
            else dec.isx_discrete_redundancy
        )
        sources = dec.local_precompute_sources(p)
        state = next(iter(p))
        for node in mean:
            total = helper(node, x, y, state, sources, p, single_target_flag=not double)
            assert total == pytest.approx(reference(node)[0], abs=1e-12)


def test_phiid_permutation_preserves_two_independent_bits_exactly():
    # Each target is the negation of the corresponding fair source.
    p = {(a, b, 1 - a, 1 - b): 0.25 for a, b in product((0, 1), repeat=2)}
    _, atoms = discrete.integrated_information_decomposition((0, 1), (2, 3), p, "mmi")
    assert sum(atoms.values()) == 2.0
    assert all(value.is_integer() for value in atoms.values())


@pytest.mark.parametrize("kind", ["mmi", "imin", "ipm", "isx"])
def test_identical_weak_sources_share_all_information(kind):
    eps = 2.0**-28
    dist = {
        (a, a, b, b): (1 + (-1) ** (a + b) * eps) / 4
        for a, b in product((0, 1), repeat=2)
    }
    # Binary symmetric channel. The next term is eps^4/(12 ln 2).
    expected = eps**2 / (2 * np.log(2))
    red = ((0,), (1,))
    funcs = [(discrete.partial_information_decomposition, red)]
    if kind != "imin":
        funcs.append((discrete.integrated_information_decomposition, (red, red)))
    for fn, node in funcs:
        local, mean = fn((0, 1), (2, 3), dist, kind)
        # Signed pointwise sums cancel to second order in eps. Expected
        # KL-based estimators can use a tighter relative tolerance.
        tol = 1e-12 if local is None else 1e-7
        assert mean[node] == pytest.approx(expected, rel=tol, abs=0)
        assert all(mass == 0 for key, mass in mean.items() if key != node)
        if local is not None:
            for ((x, _), (y, _)), atoms in local.items():
                score = np.log1p((-1) ** (x + y) * eps) / np.log(2)
                assert atoms[node] == pytest.approx(score, rel=1e-12, abs=0)


def test_zero_mass_nuisance_rows_cannot_replace_observed_local_atoms():
    p = law(4)
    expanded = {s + (0,): v for s, v in p.items()}
    expanded.update({s + (1,): 0.0 for s in p})
    off_support = next(iter(p)) + (1,)
    sources = dec.local_precompute_sources(expanded)
    for fn in (dec.ipm_discrete_redundancy, dec.isx_discrete_redundancy):
        atom = ((0,), (1,))
        args = (off_support, sources, expanded)
        assert fn(atom, (0, 1), (2, 3), *args) == 0
        assert fn((atom, atom), (0, 1), (2, 3), *args, single_target_flag=False) == 0
    for fn in (
        discrete.partial_information_decomposition,
        discrete.integrated_information_decomposition,
    ):
        for kind in ("ipm", "isx"):
            a, b = fn((0, 1), (2, 3), p, kind)
            c, d = fn((0, 1), (2, 3), expanded, kind)
            assert set(a) == set(c)
            for s in a:
                assert a[s] == pytest.approx(c[s], abs=1e-13)
            assert b == pytest.approx(d, abs=1e-13)


def test_lattice_completeness_order_and_vector_inversion():
    for n, count in [(1, 1), (2, 4), (3, 18), (4, 166)]:
        lat = load_lattice(n)
        assert len(lat) == count
        for a in lat:
            assert all(s and max(s) < n for s in a)
            assert all(
                not (set(s) <= set(t) or set(t) <= set(s))
                for s, t in combinations(a, 2)
            )
            assert lat.nodes[a]["descendants"] == {
                b for b in lat if b != a and below(b, a)
            }
    direct = load_lattice(3, 2)
    product_lat = construct_product_lattice(load_lattice(3), load_lattice(2))
    assert set(direct.edges) == set(product_lat.edges)
    values = {a: np.array([i, i * i], dtype=float) for i, a in enumerate(direct)}
    inverted = mobius_inversion(lambda atom: values[atom], direct, {})
    for node in direct:
        lower = [a for a in direct if precedes(a, node, True)]
        assert_allclose(sum(inverted.nodes[a]["pi"] for a in lower), values[node])


def test_representational_complexity_uses_the_minimum_access_order():
    avg = {((0,), (1, 2)): 0.3, ((0, 1),): 0.2, ((0, 1, 2),): 0.1}
    for backend in [discrete, gaussian, knn, mixed, neural]:
        assert backend.representational_complexity(avg) == pytest.approx(1.0 / 0.6)
        assert backend.representational_complexity(avg, max) == pytest.approx(1.3 / 0.6)
        with pytest.raises(ValueError, match="nonzero"):
            backend.representational_complexity({((0,),): 1.0, ((1,),): -1.0})


@pytest.mark.parametrize("backend", [gaussian, knn, neural, mixed])
def test_continuous_cumulative_nodes_for_scrambled_groups(backend):
    """Check all partial sums against their defining MI or log scores."""
    rng = np.random.default_rng(815)
    train, test = rng.normal(size=(2, 4, 96))
    train[2] += 0.6 * train[3]
    d = rng.integers(0, 2, size=(2, train.shape[1]))
    c = train[2:] + 0.2 * d
    inputs, target = (3, 0), (2, 1)
    cov = np.cov(train, ddof=0) + 0.2 * np.eye(4)
    flow = {
        "flow_kwargs": {"num_layers": 2, "hidden_features": 8, "seed": 3},
        "train_kwargs": {"num_epochs": 2, "batch_size": 48, "seed": 11},
    }
    kw = {
        gaussian: {"data": train, "cov": cov},
        knn: {"data": train, "k": 3, "p": 2.0},
        neural: dict(data=train.T, data_test=test.T, **flow),
        mixed: {"discrete_vars": d, "continuous_vars": c},
    }[backend]

    @lru_cache(None)
    def h(s):
        if backend is gaussian:
            return gaussian.local_differential_entropy(train, cov, s)[0]
        if backend is knn:
            return knn.differential_entropy(train, 3, s, p=2.0)[0].ravel()
        if backend is neural:
            return neural.differential_entropy(s, train.T, test.T, **flow)[0].ravel()
        a = d[[i for i in s if i < 2]]
        b = c[[i - 2 for i in s if i >= 2]]
        return mixed.shannon_entropy(a, b)[0].ravel()

    @lru_cache(None)
    def mi(a, b):
        if backend is gaussian:
            return gaussian.mutual_information(a, b, cov)
        if backend is knn:
            return knn.mutual_information(a, b, 3, train, p=2.0)[1]
        if backend is neural:
            return neural.mutual_information(a, b, train.T, test.T, **flow)[1]
        return (h(a) + h(b) - h(a + b)).mean()

    def verify_sum(node, local, mean, reference, double):
        lower = [a for a in mean if precedes(a, node, double)]
        if local is not None:
            assert_allclose(sum(local[a].ravel() for a in lower), reference, atol=1e-10)
            reference = reference.mean()
        assert sum(mean[a] for a in lower) == pytest.approx(reference, abs=1e-10)

    def remap(groups, ids):
        return [tuple(ids[i] for i in s) for s in groups]

    local, mean = backend.partial_entropy_decomposition(
        inputs=inputs + target[:1], **kw
    )
    if backend is gaussian:
        rows = list(inputs + target)
        sources = normal.local_precompute_sources(train[rows], cov[np.ix_(rows, rows)])
    for node in mean:
        expected = np.minimum.reduce([h(a) for a in remap(node, inputs + target[:1])])
        verify_sum(node, local, mean, expected, False)
        if backend is gaussian:
            assert normal.unpack_atom(node) == set().union(*node)
            values = normal.hmin_differential_redundancy(node, sources)
            assert_allclose(values[0], expected, atol=1e-12)
    for double, kind in product([True, False], ["mmi", "ipm"]):
        pid = (
            backend.integrated_information_decomposition
            if double
            else backend.partial_information_decomposition
        )
        out = pid(inputs, target, redundancy_function=kind, **kw)
        local, mean = out if kind == "ipm" else (None, out)
        for node in mean:
            a, b = node if double else (node, ((0, 1),))
            left, right = remap(a, inputs), remap(b, target)
            if kind == "mmi":
                expected = min(mi(s, t) for s in left for t in right)
            else:
                expected = (
                    np.minimum.reduce([h(s) for s in left])
                    + np.minimum.reduce([h(t) for t in right])
                    - np.minimum.reduce([h(s + t) for s in left for t in right])
                )
            verify_sum(node, local, mean, expected, double)
            if backend is gaussian:
                if kind == "mmi":
                    total = normal.mmi_differential_redundancy(
                        node, inputs, target, cov, single_target_flag=not double
                    )
                    assert total == pytest.approx(expected, abs=1e-12)
                else:
                    values = normal.ipm_differential_redundancy(
                        node, inputs, target, sources, single_target_flag=not double
                    )
                    assert_allclose(values[0], expected, atol=1e-12)


@pytest.mark.parametrize("scale", [2.0**-30, 2.0**-55])
@pytest.mark.parametrize("ids", [(0, 1), (1, 0)])
def test_differential_decompositions_keep_the_smaller_joint_atom(scale, ids):
    # For two independent coordinates h01 = h0 + h1, so the joint
    # Möbius atom h01 - max(h0,h1) is min(h0,h1). The test points are
    # far from the prior along x0. The marginal x1 supplies the minimum.
    x = np.array([[1.0, -1.0, 1.0, -1.0], [1.0, 1.0, -1.0, -1.0]])
    q = x * np.array([[scale], [2.0]])
    d = np.empty((0, 4), dtype=int)
    cov_q = np.diag([scale**2, 4.0])
    opts = {"flow_kwargs": {"num_layers": 0}, "train_kwargs": {"num_epochs": 0}}
    h = 0.5 * np.log(2 * np.pi * 4) + 0.125
    delta = np.log(2) - 0.375
    joint = ((0, 1),)
    ped = [
        gaussian.partial_entropy_decomposition(x, cov=cov_q, inputs=ids),
        neural.partial_entropy_decomposition(q.T, inputs=ids, data_test=x.T, **opts),
    ]
    gid = [
        gaussian.generalized_information_decomposition(ids, x, np.eye(2), cov_q),
        neural.generalized_information_decomposition(ids, x.T, q.T, **opts),
        mixed.generalized_information_decomposition(d, x, d, q, inputs=ids),
    ]
    for results, ref in [(ped, h), (gid, delta)]:
        for local, avg in results:
            assert_allclose(local[joint], ref, atol=1e-13, rtol=0)
            assert_allclose(avg[joint], ref, atol=1e-13, rtol=0)
    # A common extreme term must also cancel in the full contrast.
    posterior = q.copy()
    posterior[1] = x[1]
    local, avg = neural.generalized_information_decomposition(
        ids, posterior.T, q.T, data_eval=x.T, **opts
    )
    assert_allclose(sum(local.values()), delta, atol=1e-13, rtol=0)
    assert_allclose(sum(avg.values()), delta, atol=1e-13, rtol=0)


@pytest.mark.parametrize("vector", [False, True])
def test_mobius_inversion_keeps_small_residuals(vector):
    graph = load_lattice(2)
    m = 2.0**60

    def total(atom):
        value = 1.0 if len(atom) == 2 else (2 * m if atom == ((0, 1),) else m)
        return np.array([value, -value]) if vector else value

    result = mobius_inversion(total, graph, {})
    # The joint atom is 2m - m - m + 1, exactly one.
    assert_allclose(result.nodes[((0, 1),)]["pi"], [1.0, -1.0] if vector else 1.0)
    assert all(v["pi"] == 0 for _, v in graph.nodes(data=True))
