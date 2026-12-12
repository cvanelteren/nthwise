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
