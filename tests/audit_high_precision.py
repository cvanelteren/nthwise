"""Independent numerical checks of an installed nthwise build.

Run python tests/audit_high_precision.py after installing mpmath.
This slower check is separate from the default pytest suite. Reference
calculations start with the supplied binary64 data or known integer counts.
"""

import argparse
import math
from collections import defaultdict
from itertools import product

import mpmath as mp
import numpy as np
from nthwise import discrete, gaussian, impact, mixed


class Results:
    """Scale each error by the size of the quantity under test."""

    def __init__(self):
        self.errors = defaultdict(list)

    def check(self, name, actual, expected, tolerance, scale=None):
        actual = np.asarray(actual, dtype=float)
        expected = np.asarray(expected, dtype=float)
        if actual.shape != expected.shape:
            raise AssertionError(
                f"{name} returned shape {actual.shape}, expected {expected.shape}"
            )
        if scale is None:
            scale = np.max(np.abs(expected))
        error = np.max(np.abs(actual - expected))
        ratio = error / scale if scale else (0 if error == 0 else math.inf)
        if not ratio <= tolerance:
            raise AssertionError(
                f"{name}, trial {1 + len(self.errors[name])}, scaled error {ratio:.6g} "
                f"exceeds {tolerance:.6g}\nactual {actual}\nexpected {expected}"
            )
        self.errors[name].append(ratio)

    def report(self):
        for name, errors in sorted(self.errors.items()):
            print(
                f"{name:<32} {len(errors):4} checks, worst scaled error {max(errors):.3g}"
            )


def entropy(weights):
    return -mp.fsum(w * mp.log(w, 2) for w in weights if w)


STATES = list(product(range(2), repeat=3))


def marginal(p, columns):
    out = defaultdict(int)
    for state, w in zip(STATES, p):
        out[tuple(state[i] for i in columns)] += w
    return out


def binary_reference(p):
    # Every distribution with these pairwise margins has the form p + t*s.
    # The derivative vanishes when the even and odd cell products agree.
    signs = [(-1) ** sum(state) for state in STATES]
    t = mp.mpf(0)
    for _ in range(32):
        q = [w + s * t for w, s in zip(p, signs)]
        gradient = mp.fsum(s * mp.log(w) for s, w in zip(signs, q))
        if abs(gradient) < mp.eps * 128:
            break
        t -= gradient / mp.fsum(1 / w for w in q)
    else:
        raise ArithmeticError("binary maximum-entropy reference did not converge")

    def h(law, *columns):
        return entropy(marginal(law, columns).values())

    def mi(law):
        return h(law, 0, 1) + h(law, 2) - entropy(law)

    # The second competing dependency model makes X0 and X1 independent
    # within each target class. Compare its redundancy with the pair fit.
    xz, yz, z = (marginal(p, axes) for axes in [(0, 2), (1, 2), (2,)])
    independent = [xz[x, k] * yz[y, k] / z[k,] for x, y, k in STATES]
    a = h(p, 0) + h(p, 2) - h(p, 0, 2)
    b = h(p, 1) + h(p, 2) - h(p, 1, 2)
    total = mi(p)
    red = max(0, a + b - mi(independent), a + b - mi(q))
    return total, [a - red, b - red, red, total - a - b + red]


def hidden_states(rng, trial, results):
    # Split off a positive, unobserved label. Projecting it away in
    # float64 first would erase the signal in most of these examples.
    exponent = (23, 31, 47, 53, 60, 110, 150, 240, 395, 500)[trial % 10]
    rare = 2.0**-exponent
    weights = rng.multinomial(28, [0.25] * 4) + 1
    fraction = int(rng.integers(1, 8))
    law = {
        (x, y, z, 0): int(weights[2 * x + y])
        * (fraction if z else 8 - fraction)
        / 256
        * (1 - rare)
        for x, y, z in STATES
    }
    shifts = rng.multinomial(16, [0.125] * 8)
    law.update({s + (1,): rare * int(n) / 16 for s, n in zip(STATES, shifts) if n})
    with mp.workdps(80 + int(0.65 * exponent)):
        norm = math.fsum(law.values())
        p = [
            mp.fsum(mp.mpf(law.get(s + (i,), 0) / norm) for i in (0, 1)) for s in STATES
        ]
        total = mp.fsum(p)
        mi, atoms = binary_reference([w / total for w in p])
    # Each atom can vanish. Use the joint MI as their common scale.
    scale = max(float(mi), rare**2 * 1e-8)
    observed = discrete.mutual_information((0, 1), (2,), law)[1]
    results.check("discrete joint MI", observed, mi, 1e-9, scale)
    for a, b in [(0, 1), (1, 0)]:
        pid = discrete.idep_partial_information_decomposition(((a,), (b,)), (2,), law)
        actual = [pid[k] for k in ("unq0", "unq1", "red", "syn")]
        results.check(
            "discrete I_dep", actual, [atoms[a], atoms[b], *atoms[2:]], 1e-9, scale
        )


def independent_counts(rng, trial, results):
    n, m, k = [(2, 2, 2), (4, 2, 2), (4, 3, 7), (9, 5, 12), (8, 4, 24)][trial % 5]
    counts = np.outer(rng.integers(1, 63, n), rng.integers(1, 51, m))
    total = int(counts.sum())
    law = {}
    for x, y in product(range(n), range(m)):
        split = rng.multinomial(int(counts[x, y]), [1 / k] * k)
        for label, amount in enumerate(split):
            if amount:
                law[x // 2, x % 2, y, label] = int(amount) / total
    results.check(
        "independent counts", discrete.mutual_information((0, 1), (2,), law)[1], 0, 0
    )


def gaussian_kl(rng, trial, results):
    # Compute the definition by inversion in high precision and rescale
    # individual coordinates by exact powers of two for nthwise.
    n = 1 + trial % 6
    base = rng.normal(size=(n, n))
    noise = rng.normal(size=(n, n))
    q = base @ base.T + np.eye(n)
    p = q + (noise + noise.T) * 10.0 ** rng.uniform(-14, -3)
    x = rng.normal(size=(n, 7))
    if np.array_equal(p, q):
        mean = 0.0
        local = [0.0] * 7
    else:
        P, Q, X = (mp.matrix(a.tolist()) for a in (p, q, x))
        X -= X * mp.ones(7, 7) / 7
        ratio = Q**-1 * P
        logdet = mp.log(mp.det(ratio))
        mean = (mp.fsum(ratio[i, i] for i in range(n)) - n - logdet) / 2
        quad = X.T * (Q**-1 - P**-1) * X
        local = [(quad[i, i] - logdet) / 2 for i in range(7)]
    units = np.exp2(rng.integers(-300, 300, size=n))
    p, q = (a * np.outer(units, units) for a in (p, q))
    results.check(
        "Gaussian KL", gaussian.kullback_leibler_divergence(p, q), mean, 1e-10
    )
    found = gaussian.local_kullback_leibler_divergence(p, q, x * units[:, None])[0]
    results.check("Gaussian local log ratio", found.ravel(), local, 1e-10)


def hidden_classes(rng, trial, results):
    # Equal-sized fitted normal classes. Marginalize an unobserved label
    # directly in the density before computing the information density.
    n = (2, 3, 7)[trial % 3]
    samples = int(rng.integers(3, 8))
    gap = (0.2, 1.5, 4.0, 16.0, 32.0)[trial % 5]
    delta = 2.0 ** -(16, 23, 38, 45)[trial % 4]
    labels = np.repeat(np.indices((2, n)).reshape(2, -1), samples, axis=1)
    raw = rng.normal(size=(n, samples)).ravel() + gap * np.repeat(np.arange(n), samples)
    x = np.tile(raw, 2)
    if (trial // 4) % 2:
        x *= 1 + delta * (2 * labels[0] - 1)
    else:
        x += delta * (2 * labels[0] - 1)
    order = rng.permutation(x.size)
    x, labels = x[order], labels[:, order]
    components = []
    for i, j in product(range(2), range(n)):
        group = [mp.mpf(v) for v in x[(labels[0] == i) & (labels[1] == j)]]
        mu = mp.fsum(group) / samples
        var = mp.fsum((v - mu) ** 2 for v in group) / samples
        components.append((i, mu, var))

    def information(v, observed):
        likelihood = [
            mp.exp(-((v - m) ** 2) / (2 * s)) / mp.sqrt(s) for _, m, s in components
        ]
        joint = mp.fsum(
            w for (label, _, _), w in zip(components, likelihood) if label == observed
        )
        return mp.log(2 * joint / mp.fsum(likelihood))

    expected = [information(mp.mpf(v), i) for v, i in zip(x, labels[0])]
    local, mean = mixed.conditional_mutual_information(
        (0,), (2,), (), labels, x[None, :], "gaussian_mixture"
    )
    results.check("mixture local information", local[0], expected, 1e-8)
    results.check("mixture mean information", mean, mp.fsum(expected) / x.size, 1e-8)


def markov_chain(rng, trial, results):
    # Use a direct linear solve for the stationary law, then power the
    # matrix separately at every lag. Dyadic transition rows sum to one.
    n = 3 + trial % 5
    scale = 2.0 ** -(9, 17, 28, 40, 52)[trial % 5]
    q = rng.integers(1, 32, size=(n, n)) * scale
    np.fill_diagonal(q, 0)
    np.fill_diagonal(q, 1 - q.sum(axis=1))
    transition = mp.matrix(q.tolist())
    system = transition.T - mp.eye(n)
    system[n - 1, :] = mp.ones(1, n)
    pi = mp.lu_solve(system, mp.matrix([0] * (n - 1) + [1]))
    table = np.column_stack((rng.permutation(n) % 2, np.arange(n)))
    lags = [0, 3, 2, 1, 7, 5, 0]
    joint = [mp.diag(list(pi)) * (transition**t) for t in lags]
    for mode in ("source", "sink"):
        ref = []
        for labels in table.T:
            aggregate = mp.matrix(np.eye(int(labels.max()) + 1)[labels].T.tolist())
            baseline = entropy(aggregate * pi) + entropy(pi)
            ref.append(
                [
                    baseline - entropy(aggregate * (p if mode == "source" else p.T))
                    for p in joint
                ]
            )
        found = impact.exact_markov_information_decay(q, table, lags=lags, mode=mode)
        results.check(f"Markov {mode} MI", found, ref, 1e-11)


def fitted_bivariate(rng, trial, results):
    # Evaluate the bivariate normal by its determinant and explicit inverse.
    # Use the actual rounded observations, including the small residual.
    sizes = rng.integers(7, 15, size=2 + trial % 2)
    labels = rng.permutation(np.repeat(np.arange(len(sizes)), sizes))
    n = len(labels)
    a, b = rng.normal(size=(2, n))
    r = 2.0 ** -(8, 17, 24, 27, 33, 38, 42)[trial % 7]
    b = 1.375 * a + r * (b + labels)
    e = (-600, -35, 0, 49, 600)[trial % 5]
    data = np.array([np.ldexp(a, e), np.ldexp(b, -e)])
    points = [(mp.mpf(x), mp.mpf(y)) for x, y in data.T]

    def density(index):
        count = len(index)
        mx, my = (mp.fsum(points[i][j] for i in index) / count for j in (0, 1))
        centered = [(x - mx, y - my) for x, y in points]
        vx, xy, vy = (
            mp.fsum(centered[i][j] * centered[i][k] for i in index) / count
            for j, k in [(0, 0), (0, 1), (1, 1)]
        )
        det = vx * vy - xy**2
        norm = mp.log(2 * mp.pi) + mp.log(det) / 2
        joint = [
            -norm - (vy * x**2 - 2 * xy * x * y + vx * y**2) / (2 * det)
            for x, y in centered
        ]

        def marginal(j, v):
            base = -mp.log(2 * mp.pi * v) / 2
            return [base - row[j] ** 2 / (2 * v) for row in centered]

        return joint, marginal(0, vx), marginal(1, vy)

    pooled, log_x, log_y = density(range(n))
    local = [p - x - y for p, x, y in zip(pooled, log_x, log_y)]
    results.check(
        "fitted Gaussian joint",
        -gaussian.local_differential_entropy(data)[0],
        pooled,
        1e-10,
    )
    results.check(
        "fitted Gaussian information",
        gaussian.local_mutual_information((0,), (1,), data)[0],
        local,
        1e-10,
    )
    results.check(
        "fitted Gaussian conditional",
        gaussian.local_conditional_entropy((1,), (0,), data)[0],
        [x - p for x, p in zip(log_x, pooled)],
        1e-10,
    )
    groups = [np.flatnonzero(labels == i) for i in range(len(sizes))]
    weights = [mp.mpf(len(ids)) / n for ids in groups]
    fits = [density(ids)[0] for ids in groups]
    own = [fits[j][i] for i, j in enumerate(labels)]
    label = labels[None, :]
    point, mean = mixed.shannon_entropy(label, data)
    joint = [-p - mp.log(weights[j]) for p, j in zip(own, labels)]
    results.check("mixed fitted joint", point[0], joint, 1e-10)
    results.check("mixed fitted mean entropy", mean, mp.fsum(joint) / n, 1e-10)
    mix = [
        mp.log(mp.fsum(w * mp.exp(g[i]) for w, g in zip(weights, fits)))
        for i in range(n)
    ]
    for estimator, reference in [("gaussian", pooled), ("gaussian_mixture", mix)]:
        expected = [x - y for x, y in zip(own, reference)]
        point, mean = mixed.mutual_information(label, data, estimator)
        results.check(f"mixed {estimator} local", point[0], expected, 1e-10)
        results.check(f"mixed {estimator} mean", mean, mp.fsum(expected) / n, 1e-10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20261213)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    results = Results()
    checks = (
        hidden_states,
        independent_counts,
        gaussian_kl,
        hidden_classes,
        markov_chain,
        fitted_bivariate,
    )
    # Adding trials for one measure never changes the others' fixtures.
    with mp.workdps(112):
        for check, seed in zip(
            checks, np.random.SeedSequence(args.seed).spawn(len(checks))
        ):
            rng = np.random.default_rng(seed)
            for trial in range(args.trials):
                check(rng, trial, results)
    results.report()


if __name__ == "__main__":
    main()
