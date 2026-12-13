"""Cross-check the optional template counter and CPU-only installation."""

import numpy as np
import pytest
from nthwise import _core, gpu, knn


def test_gpu_is_explicit():
    names = gpu.devices()
    assert isinstance(names, list)
    if not hasattr(_core, "gpu"):
        assert not names
        with pytest.raises(RuntimeError, match="gpu"):
            gpu.TemplateCounter()
    else:
        with pytest.raises(RuntimeError, match="No matching"):
            gpu.TemplateCounter("missing-adapter-for-test")
        if names:
            assert gpu.TemplateCounter().device == names[0]


@pytest.mark.skipif(not hasattr(_core, "gpu"), reason="optional gpu feature")
def test_counter_parity_and_input_validation():
    rng = np.random.default_rng(42)
    for device in ["cpu", *gpu.devices()]:
        counter = gpu.TemplateCounter(device)
        assert counter.device == device
        edge = np.array([-1.0, -1.0, -7.0, 5.0, -6.0, 4.0, -5.0, 7.0])
        assert counter.sample_entropy(edge) == pytest.approx(np.log(2))
        assert counter.cross_sample_entropy(edge, 2 * edge + 8) == pytest.approx(
            -np.log(0.8)
        )
        translated = np.array(
            [5, 5, 8, -8, -2, 8, -4, 2, 0, 8, -7, 7, 0, -3, 0, -2, -1, -4.0]
        )
        assert counter.cross_sample_entropy(
            translated, 3 * translated + 7
        ) == pytest.approx(-np.log(18 / 22))
        zero = np.array([1.0, 0, 1, 0, 0, -4])
        assert counter.cross_sample_entropy(zero, 3 * zero + 7, r=0.0) == pytest.approx(
            -np.log(4 / 6)
        )
        assert counter.cross_sample_entropy(
            zero, (10**12 * zero + 7) / 2.0**40, r=0.0
        ) == pytest.approx(-np.log(4 / 6))
        x, y = np.zeros((2, 26))
        x[-4:] = [-56, 49, 56, 64]
        y[-4:] = [158, -158, 2031, -2031]
        assert counter.cross_sample_entropy(x, y) == pytest.approx(-np.log(400 / 441))
        # A one-step difference has standardized length sqrt(3/2).
        # Dividing by a rounded sqrt(2/3) would drop boundary pairs.
        steps = np.repeat([0.0, 1.0, 2.0], 2)
        r = np.sqrt(1.5)
        assert counter.cross_sample_entropy(steps, steps[::-1], r=r) == pytest.approx(
            -np.log(8 / 11)
        )
        assert np.isinf(
            counter.cross_sample_entropy(steps, steps[::-1], r=np.nextafter(r, 0.0))
        )
        # Two distinct scales give an exact first distance of sqrt(3/2)-1.
        first = 0.22474487139158905
        a = np.tile(steps - 1, 11)
        b = np.tile([1.0, 1.0, -1.0, -1.0, 1.0, -1.0], 11)
        assert np.isinf(counter.cross_sample_entropy(a, b, r=np.nextafter(first, 0.0)))
        assert counter.cross_sample_entropy(a, b, r=first) == pytest.approx(
            -np.log(220 / 441)
        )
        dyadic = translated * ((10**10 + 1) / 2**33)
        assert counter.sample_entropy(dyadic) == pytest.approx(np.log(3))
        decimal = np.array([-0.1, -0.1, -0.7, 0.5, -0.6, 0.4, -0.5, 0.7])
        assert counter.cross_sample_entropy(decimal, decimal) == pytest.approx(
            -np.log(8 / 10)
        )
        a = np.array([0.6, -1.3, -0.6, 0.8, 0.9])
        b = a * 5 + 0.3
        for u, v in [(a, b), (b, a)]:
            r = 3.752180872107164e-17
            assert counter.cross_sample_entropy(u, v, r=r) == 0.0
            assert np.isinf(counter.cross_sample_entropy(u, v, np.nextafter(r, 0.0)))
        for n in (257, 65, 12, 3, 2, 0, 128):
            for data in (
                rng.normal(size=(2, n)),
                rng.integers(-2, 3, size=(2, n)).astype(float),
                np.zeros((2, n)),
            ):
                # Views, ties, extreme scales and the inclusive boundary.
                for scale, r in [(1.0, 0.0), (1e-180, 0.2), (1e180, 1.0)]:
                    a = (data * scale)[:, ::-1]
                    for normalize in (False, True):
                        assert counter.sample_entropy(
                            a[0], r, normalize
                        ) == knn.sample_entropy((0,), a, r=r, normalize_r=normalize)
                    assert counter.cross_sample_entropy(
                        a[0], a[1], r
                    ) == knn.cross_sample_entropy((0,), (1,), a, r=r)
        for invalid in [np.nan, np.inf, -np.inf]:
            with pytest.raises(ValueError):
                counter.sample_entropy([0, invalid, 1])
            with pytest.raises(ValueError):
                counter.cross_sample_entropy([1, 0], [1, invalid])
        for r in [-1, np.nan, np.inf]:
            with pytest.raises(ValueError):
                counter.sample_entropy([0, 1, 2], r=r)
        with pytest.raises(ValueError):
            counter.sample_entropy(np.zeros((2, 20)))
        with pytest.raises(ValueError):
            counter.cross_sample_entropy([1, 2], [1, 2, 3])
