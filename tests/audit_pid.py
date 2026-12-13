"""Exhaustive binary supports and weighted discrete PID reference calculations.

Run python tests/audit_pid.py on an installed build. Add --dit to evaluate
the two-source estimates against dit on the same full-support fixtures.
The independent references use only Decimal and NumPy.
"""

import argparse
import json
import random
from decimal import Decimal as D
from decimal import localcontext
from functools import lru_cache
from itertools import combinations, product
from math import prod

import numpy as np
from nthwise import __version__, discrete

S = list(product((0, 1), repeat=3))
EVEN = [i for i, x in enumerate(S) if sum(x) % 2 == 0]
ODD = [i for i, x in enumerate(S) if sum(x) % 2 == 1]
with localcontext() as context:
    context.prec = 60
    LOG2 = D(2).ln()


def pairwise_fit(p):
    """Match the products of even and odd cells at fixed pair marginals."""
    a, b = -min(p[i] for i in EVEN), min(p[i] for i in ODD)
    if a == b:
        return p
    for _ in range(220):
        t = (a + b) / 2
        if t == a or t == b:
            break
        even = prod(p[i] + t for i in EVEN)
        odd = prod(p[i] - t for i in ODD)
        if even > odd:
            b = t
        elif even < odd:
            a = t
        else:
            a = b = t
            break
    t = (a + b) / 2
    q = [v + t if i in EVEN else v - t for i, v in enumerate(p)]
    assert min(q) >= 0 and abs(prod(q[i] for i in EVEN) - prod(q[i] for i in ODD)) < D(
        "1e-52"
    )
    return q


def marg(p, index):
    m = {}
    for state, v in zip(S, p):
        key = tuple(state[i] for i in index)
        m[key] = m.get(key, D(0)) + v
    return m


@lru_cache(maxsize=16384)
def h(v):
    return -v * v.ln() / LOG2 if v > 0 else D(0)


def entropy(p, index):
    return sum(h(x) for x in marg(p, index).values())


def joint_mi(p):
    return entropy(p, [0, 1]) + entropy(p, [2]) - entropy(p, [0, 1, 2])


def binary_reference(p):
    xz, yz, z = [marg(p, idx) for idx in [(0, 2), (1, 2), (2,)]]
    q = [(xz[x, t] * yz[y, t] / z[t,] if z[t,] else D(0)) for x, y, t in S]
    r = pairwise_fit(p)
    mx, my = [entropy(p, [i]) + entropy(p, [2]) - entropy(p, [i, 2]) for i in (0, 1)]
    common = max(D(0), mx + my - joint_mi(q), mx + my - joint_mi(r))
    return {
        "red": common,
        "unq0": mx - common,
        "unq1": my - common,
        "syn": joint_mi(p) - mx - my + common,
    }


def cases():
    for mask in range(1, 256):
        yield "uniform", [(mask >> i) & 1 for i in range(8)]
    rng = random.Random(116904)
    for i in range(512):
        support = 255 if i < 256 else rng.randrange(1, 256)
        yield (
            "weighted",
            [rng.randint(1, 10**6) * ((support >> j) & 1) for j in range(8)],
        )


def binary_idep():
    s = {"uniform": 0, "weighted": 0, "mean_atoms": 0, "max_mean_error_bits": 0.0}
    for label, w in cases():
        p = [D(v) / sum(w) for v in w]
        expected = binary_reference(p)
        law = {x: float(v) for x, v in zip(S, p) if v}
        actual = discrete.idep_partial_information_decomposition(
            ((0,), (1,)), (2,), law
        )
        assert actual.keys() == expected.keys()
        errors = [abs(float(D.from_float(actual[k]) - v)) for k, v in expected.items()]
        assert all(e < 1e-10 for e in errors), (w, errors)
        s["max_mean_error_bits"] = max(s["max_mean_error_bits"], max(errors))
        s["mean_atoms"] += 4
        s[label] += 1
    assert (s["uniform"], s["weighted"]) == (255, 512)
    return s


def mi(xy):
    product_law = xy.sum(1, keepdims=True) * xy.sum(0, keepdims=True)
    mask = xy > 0
    return float((xy[mask] * np.log2(xy[mask] / product_law[mask])).sum())


def block_mi(p):
    return mi(p.reshape((-1, p.shape[-1])))


def nonbinary_idep(rng):
    # q is a product of pair potentials, hence maximizes entropy at its
    # pairwise marginals. A hole in one factor forces that pair to have zero
    # mass throughout the feasible set. Shift a 2x2x2 block without changing
    # any pairwise sums. No iterative optimizer is used in the reference.
    report = {"laws": 0, "structural_zeros": 0, "atoms": 0, "max_abs_error_bits": 0.0}
    for size in [(2, 3, 3), (3, 3, 3), (4, 3, 5), (5, 5, 4)]:
        a, b, c = size
        for i in range(64):
            ab = rng.uniform(0.1, 2.0, (a, b, 1))
            ac = rng.uniform(0.1, 2.0, (a, 1, c))
            bc = rng.uniform(0.1, 2.0, (1, b, c))
            if i % 2:
                ab[-1, -1, 0] = 0
                report["structural_zeros"] += 1
            q = ab * ac * bc
            q /= q.sum()
            p = q.copy()
            parity = np.array(
                [(-1) ** sum(x) for x in product(range(2), repeat=3)]
            ).reshape((2, 2, 2))
            block = p[:2, :2, :2]
            block += parity * (rng.uniform(-0.95, 0.95) * block.min())
            for axis in range(3):
                assert np.max(np.abs(p.sum(axis) - q.sum(axis))) < 1e-14
            xz = p.sum(axis=1)
            yz = p.sum(axis=0)
            independent = xz[:, None, :] * yz[None, :, :] / xz.sum(axis=0)
            x, y = mi(xz), mi(yz)
            red = max(0.0, x + y - block_mi(q), x + y - block_mi(independent))
            expected = {
                "red": red,
                "unq0": x - red,
                "unq1": y - red,
                "syn": block_mi(p) - x - y + red,
            }
            law = {s: float(p[s]) for s in np.ndindex(*size) if p[s] > 0}
            actual = discrete.idep_partial_information_decomposition(
                ((0,), (1,)), (2,), law
            )
            assert actual.keys() == expected.keys()
            errors = [abs(actual[k] - v) for k, v in expected.items()]
            assert all(e < 1e-10 for e in errors), (size, i, errors)
            report["laws"] += 1
            report["atoms"] += len(errors)
            report["max_abs_error_bits"] = max(
                report["max_abs_error_bits"], max(errors)
            )
    return report


STATES = list(product((0, 1), repeat=4))
SETS = [s for n in range(1, 4) for s in combinations(range(3), n)]
NODES = [
    tuple(s)
    for n in range(1, 8)
    for s in combinations(SETS, n)
    if all(not (set(a) <= set(b) or set(b) <= set(a)) for a, b in combinations(s, 2))
]
assert len(NODES) == len(set(NODES)) == 18
# Rows are redundant information, columns are atoms.
Z = np.array(
    [
        [all(any(set(a) <= set(b) for a in lower) for b in upper) for lower in NODES]
        for upper in NODES
    ],
    dtype=int,
)
INV = np.rint(np.linalg.inv(Z)).astype(int)
assert np.array_equal(Z @ INV, np.eye(18))


def event_reference(states, w, kind):
    """Direct event sums. Evaluate only cells with positive probability."""
    rows = np.array(states)
    agree = rows[:, None, :] == rows[None, :, :]
    events = {s: agree[:, :, s].all(axis=2) for s in SETS}
    target = agree[:, :, 3]
    py = w @ target.T
    result = []
    for node in NODES:
        if kind == "isx":
            union = np.logical_or.reduce([events[s] for s in node])
            x = w @ union.T
            xy = w @ (union & target).T
        else:
            # Minimum information content means maximum event probability.
            x = np.maximum.reduce([w @ events[s].T for s in node])
            xy = np.maximum.reduce([w @ (events[s] & target).T for s in node])
        ratio = np.divide(xy, x * py, out=np.ones_like(w), where=w > 0)
        result.append(np.log2(ratio))
    atom = np.stack(result, axis=2) @ INV.T
    return atom, np.einsum("ij,ijk->ik", w, atom)


def binary_laws():
    for start in range(1, 2**16, 512):
        support = np.arange(start, min(2**16, start + 512))[:, None]
        w = ((support >> np.arange(16)) & 1).astype(float)
        yield "uniform", STATES, w / w.sum(axis=1, keepdims=True)
    rng = np.random.default_rng(116903)
    w = rng.integers(1, 1000001, size=(512, 16)).astype(float)
    w[:256] *= rng.choice([False, True], size=(256, 16))
    assert np.all(w.sum(axis=1) > 0)
    yield "weighted", STATES, w / w.sum(axis=1, keepdims=True)


def nonbinary_laws(rng):
    for size in [(3, 2, 2, 3), (3, 3, 3, 3), (4, 3, 2, 5), (2, 5, 3, 3)]:
        grid = list(product(*(range(n) for n in size)))
        for i in range(64):
            states = [x for x in grid if i % 2 == 0 or rng.random() > 0.4]
            w = rng.dirichlet(np.ones(len(states)))
            yield "weighted", states, w[None, :]


def event_checks(batches):
    stats = {
        kind: {
            "uniform": 0,
            "weighted": 0,
            "mean_atoms": 0,
            "pointwise_atoms": 0,
            "max_mean_error_bits": 0.0,
            "max_pointwise_error_bits": 0.0,
        }
        for kind in ("ipm", "isx")
    }
    for label, states, w in batches:
        for kind, s in stats.items():
            local, avg = event_reference(states, w, kind)
            for i, weights in enumerate(w):
                keep = np.flatnonzero(weights)
                p = {states[j]: float(weights[j]) for j in keep}
                point, mean = discrete.partial_information_decomposition(
                    (0, 1, 2), (3,), p, kind
                )
                assert len(point) == len(p) and len(mean) == 18
                assert all(len(entry) == 18 for entry in point.values())
                actual_mean = np.array([mean[k] for k in NODES])
                actual_local = np.array(
                    [
                        [vals[k] for k in NODES]
                        for state in p
                        for vals in [point[(state[:3], state[3:])]]
                    ]
                )
                e1 = float(np.max(np.abs(actual_mean - avg[i])))
                e2 = float(np.max(np.abs(actual_local - local[i, keep])))
                if not (e1 < 1e-10 and e2 < 1e-10):
                    raise AssertionError((kind, p, e1, e2))
                s["max_mean_error_bits"] = max(s["max_mean_error_bits"], e1)
                s["max_pointwise_error_bits"] = max(s["max_pointwise_error_bits"], e2)
                s["mean_atoms"] += len(mean)
                s["pointwise_atoms"] += actual_local.size
                s[label] += 1
    return stats


def dit_comparison(law):
    import dit
    from dit import pid

    cells = [D.from_float(float(law[x])) for x in S]
    exact = binary_reference([c / sum(cells) for c in cells])
    a = discrete.idep_partial_information_decomposition(((0,), (1,)), (2,), law)
    q = pid.PID_dep(
        dit.Distribution(["".join(map(str, x)) for x in law], list(law.values()))
    )
    b = {
        "red": q[((0,), (1,))],
        "unq0": q[((0,),)],
        "unq1": q[((1,),)],
        "syn": q[((0, 1),)],
    }

    def err(x):
        return max(abs(float(D.from_float(float(x[k])) - v)) for k, v in exact.items())

    return {
        "nthwise_vs_reference": err(a),
        "dit_vs_reference": err(b),
        "nthwise_vs_dit": max(abs(float(a[k] - b[k])) for k in exact),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dit", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with assertions enabled")
    rng = np.random.default_rng(116906)
    with localcontext() as ctx:
        ctx.prec = 60
        report = {
            "nthwise": __version__,
            "decimal_digits": ctx.prec,
            "binary_idep": binary_idep(),
            "nonbinary_idep": nonbinary_idep(rng),
            "nonbinary": event_checks(nonbinary_laws(rng)),
        }
        if args.dit:
            import dit

            samples = np.random.default_rng(116905).dirichlet(np.ones(8), 100)
            errors = [dit_comparison(dict(zip(S, w.tolist()))) for w in samples]
            largest = {k: max(row[k] for row in errors) for k in errors[0]}
            assert largest["nthwise_vs_reference"] < 1e-12
            report.update(dit=dit.__version__, full_support=largest)
    report["binary"] = event_checks(binary_laws())
    for method in ("ipm", "isx"):
        s = report["binary"][method]
        assert (s["uniform"], s["weighted"]) == (65535, 512)
        assert report["nonbinary"][method]["weighted"] == 256
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
