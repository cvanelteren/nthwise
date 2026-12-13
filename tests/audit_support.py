"""Check Gaussian support volumes, local scores and numerical dimension.

Run python tests/audit_support.py on an installed build. The experiment
compares two answers, the fit attainable from binary64 observations and
the analytic law before rounding. They need not be identifiable from
the same measurements. No solver from nthwise supplies a reference.
"""

from collections import Counter
from fractions import Fraction
from itertools import combinations_with_replacement, permutations, product

import numpy as np
from nthwise import gaussian


def scores(*rows):
    """Normal scores only on the well-conditioned latent coordinates."""
    x = np.stack(rows)
    x -= x.mean(axis=1, keepdims=True)
    cov = x @ x.T / x.shape[1]
    normalizer = len(rows) * np.log(2 * np.pi) + np.linalg.slogdet(cov)[1]
    return (normalizer + (x * np.linalg.solve(cov, x)).sum(axis=0)) / 2


def match(source, copy):
    """Test scaling by a quotient and its two neighbors on these normal inputs."""
    i = np.argmax(abs(source))
    q = copy[i] / source[i]
    for s in (q, np.nextafter(q, -np.inf), np.nextafter(q, np.inf)):
        if np.array_equal(source * s, copy):
            return float(s)
    return None


def residual(source, copy):
    """Compare small differences in centered squared errors exactly."""

    def centered(row):
        values = list(map(Fraction.from_float, row.tolist()))
        mean = sum(values) / len(values)
        return [v - mean for v in values]

    x, y = centered(source), centered(copy)
    xx = sum(v * v for v in x)
    xy = sum(v * w for v, w in zip(x, y))
    return sum(w * w for w in y) - xy * xy / xx


def log_area(p, q, row, scale):
    """Sum the squared minors of the map from the latent plane."""
    r = p * p / q
    factors = np.ones(3)
    factors[row] = np.hypot(1, scale)
    a, b, c = factors
    minors = (a * b * p * p, a * c * q * r, b * c * r * (p * p + (1 + p) * q))
    return np.log(np.hypot.reduce(minors))


def fixtures():
    broad = ([3, 20, 42], [24, 27, 30], [28, 34], [0, 8, 16, 32], range(3), 1e-10)
    close = (
        [3, 20, 42, 71, 81, 123],
        [25, 26, 27],
        [40, 43, 45],
        [8, 16, 32, 64],
        range(2),
        1e-6,
    )
    for seeds, ks, js, offsets, sources, tolerance in (broad, close):
        for seed in seeds:
            x0, y, t = (
                np.random.default_rng(seed).integers(-7, 8, (3, 37)).astype(float)
            )
            h = scores(x0, y)
            hc = scores(x0, y, t) - scores(t)
            for k, j, offset in product(ks, js, offsets):
                p, q = 2.0**-k, 2.0**-j
                x = x0 + offset
                rows = (x + p * y, (1 + p) * x + p * y, p * p / q * (x + (p + q) * y))
                for row, m in product(sources, (1.1, 3.7, 0.1, 1.8)):
                    yield rows, t, h, hc, p, q, row, m, tolerance


def check_plane():
    counts = Counter()
    worst = Counter()
    for rows, t, h, hc, p, q, source, scale, tolerance in fixtures():
        copy = scale * rows[source]
        matches = {
            i: s for i, row in enumerate(rows) if (s := match(row, copy)) is not None
        }
        if source not in matches:
            raise AssertionError(
                "The original scale was not recoverable on this fixture"
            )
        ambiguous = len(matches) > 1
        chosen = (
            min(matches, key=lambda i: residual(rows[i], copy)) if ambiguous else source
        )
        volume = log_area(p, q, chosen, matches[chosen])
        original = log_area(p, q, source, scale)
        data = np.stack([*rows, copy, t])
        label = "ambiguous" if ambiguous else "unique"
        counts["datasets"] += 1
        counts["ambiguous datasets"] += int(ambiguous)
        means = []
        checks = []
        for ids in ((0, 1, 2, 3), (3, 2, 1, 0)):
            marginal = gaussian.local_differential_entropy(data, idxs=ids)
            conditional = gaussian.local_conditional_entropy(ids, (4,), data)
            mi = gaussian.local_mutual_information(ids, (4,), data)
            means.append(marginal.mean())
            checks.extend(
                [
                    (marginal, h + volume, h + original),
                    (conditional, hc + volume, hc + original),
                    (mi, h - hc, h - hc),
                ]
            )
        checks.append((means[0] - means[1], 0.0, 0.0))
        for value, fit, generator in checks:
            error = float(np.max(np.abs(value - fit)))
            gap = float(np.max(np.abs(value - generator)))
            if not error <= 1e-10 or not np.isfinite(gap):
                raise AssertionError((p, q, source, scale, matches, error, gap))
            if gap > tolerance:
                if not ambiguous:
                    raise AssertionError(("unique generator", p, q, source, scale, gap))
                counts["ambiguous generator differences"] += 1
            counts[f"{label} checks"] += 1
            worst["fit"] = max(worst["fit"], error)
            worst["generator"] = max(worst["generator"], gap)
    for key, n in sorted(counts.items()):
        print(f"{key}  {n}")
    for key, d in sorted(worst.items()):
        print(f"Largest absolute discrepancy from {key}  {d:.6g} nats")


def fitted_pair(measurements, units, second, target):
    """Direct bivariate normal calculation on a fitted axis and a second signal."""
    aligned = set()
    for row, scale in zip(measurements, units):
        x = list(map(Fraction, (row / scale).tolist()))
        aligned.add(tuple(v - x[0] for v in x))
    mean = [sum(t) / len(t) for t in zip(*aligned)]
    mid = (min(mean) + max(mean)) / 2

    def center(values):
        raw = list(map(Fraction, map(float, values)))
        mean = sum(raw) / len(raw)
        return [v - mean for v in raw]

    def cov(x, y):
        return sum(a * b for a, b in zip(x, y)) / len(x)

    x, y, t = center([v - mid for v in mean]), center(second), center(target)
    xx, yy, tt = cov(x, x), cov(y, y), cov(t, t)
    xy, xt, yt = cov(x, y), cov(x, t), cov(y, t)
    det = xx * yy - xy * xy
    a = (xt * yy - yt * xy) / det
    b = (yt * xx - xt * xy) / det
    variance = tt - a * xt - b * yt
    base = np.log(2 * np.pi * np.linalg.norm(units)) + 0.5 * np.log(float(det))
    h, mi = [], []
    for u, v, w in zip(x, y, t):
        norm = (yy * u * u + xx * v * v - 2 * xy * u * v) / det
        h.append(base + 0.5 * float(norm))
        delta = w * w / tt - (w - a * u - b * v) ** 2 / variance
        mi.append(0.5 * (np.log(float(tt / variance)) + float(delta)))
    return np.array(h), np.array(mi)


def check_replicates():
    """Distinguish changes in the stored input from changes in the algorithm."""
    x, y, z, u, s = 2.0 * np.indices((2,) * 5).reshape(5, -1) - 1
    rng = np.random.default_rng(42)
    steps = product(
        (50, 51, 52),
        (30, 40, 47),
        (1, -1, 2.0**80, -(2.0**-80)),
        range(5),
        (0, 1, -0.5),
    )
    target = y + z + s
    latent = 0.5 * np.log(1.5) + target**2 / 6 - (z + s) ** 2 / 4
    checks = changed = 0
    worst = 0.0
    for j, k, scale, mode, shift in steps:
        errors = ([z, -z], [z, -z, z], [z, -z, 0], [z, -z, u, -u], [z, u, -(z + u)])[
            mode
        ]
        units = np.ones(len(errors))
        units[1] = scale
        if mode == 1:
            units[2] = 2
        rows = [
            units[i] * (x + 2.0**-j * err + shift * (i % 3 - 1))
            for i, err in enumerate(errors)
        ]
        second = x + 2.0**-k * y
        data = np.stack([*rows, second, target])
        h, mi = fitted_pair(rows, units, second, target)
        changed += int(np.max(abs(mi - latent)) > 1e-12)
        n = len(rows) + 1
        left, right = tuple(range(n)), (n,)
        for _ in range(4):
            ids = rng.permutation(n)
            samples = rng.permutation(x.size)
            d = data[[*ids, n]][:, samples]
            for actual, expected in (
                (gaussian.local_differential_entropy(d, idxs=left), h),
                (gaussian.local_conditional_entropy(left, right, d), h - mi),
                (gaussian.local_mutual_information(left, right, d), mi),
                (gaussian.local_mutual_information(right, left, d), mi),
            ):
                error = float(np.max(abs(actual - expected[samples])))
                if not error <= 3e-12:
                    raise AssertionError((j, k, scale, mode, shift, error))
                checks += 1
                worst = max(worst, error)
    print(f"Replicate checks  {checks}, largest error {worst:.6g} nats")
    print(f"Datasets where the stored measurements changed the fitted MI  {changed}")


def check_rank_boundary():
    """Permutation invariance and MI identities at the angular cutoff."""
    x, y, z, u = 2.0 * np.indices((2,) * 4).reshape(4, -1) - 1
    eps = np.finfo(float).eps
    grid = (1, 4, 8, 12, 15, 16, 17, 18, 24, 32, 40, 64)
    rng = np.random.default_rng(42)
    checks = 0
    worst = 0.0
    left, right = (0, 1, 2), (3,)
    for a, b in combinations_with_replacement(grid, 2):
        for direction in (y, z, y + z):
            rows = np.stack([x, x + a * eps * y, x + b * eps * direction, y + z + u])
            reference = (
                gaussian.local_differential_entropy(rows, idxs=left),
                gaussian.local_conditional_entropy(left, right, rows),
                gaussian.local_mutual_information(left, right, rows),
            )
            for order in permutations(left):
                samples = rng.permutation(x.size)
                d = rows[[*order, 3]][:, samples]
                restore = np.argsort(samples)
                h = gaussian.local_differential_entropy(d, idxs=left)[:, restore]
                hc = gaussian.local_conditional_entropy(left, right, d)[:, restore]
                mi = gaussian.local_mutual_information(left, right, d)[:, restore]
                reverse = gaussian.local_mutual_information(right, left, d)[:, restore]
                for actual, expected in zip(
                    (h, hc, mi, reverse, h - hc), (*reference, mi, mi)
                ):
                    error = float(np.max(abs(actual - expected)))
                    if not error <= 3e-12:
                        raise AssertionError((a, b, order, error))
                    worst = max(worst, error)
                    checks += 1
    print(f"Rank boundary checks  {checks}, largest error {worst:.6g} nats")


if __name__ == "__main__":
    check_plane()
    check_replicates()
    check_rank_boundary()
