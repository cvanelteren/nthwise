"""Direct LZ78 parsing with the package convention for an incomplete suffix."""

from itertools import product
from math import log2

import numpy as np
import pytest
from nthwise import discrete as d


def parse(x, seed=()):
    phrases = set(seed)
    pending = ()
    for symbol in x:
        pending += (symbol,)
        if pending not in phrases:
            phrases.add(pending)
            pending = ()
    c = len(phrases) - len(seed)
    return (c * log2(c) / len(x) if c else 0.0), phrases


def test_all_short_binary_strings_and_reference_dictionaries():
    words = [x for n in range(6) for x in product("ab", repeat=n)]
    for x in words:
        complexity, phrases = parse(x)
        actual, dictionary = d.lempel_ziv_complexity(x, return_dictionary=True)
        assert actual == pytest.approx(complexity, abs=1e-14)
        assert dictionary == {tuple((s,) for s in phrase) for phrase in phrases}
        for y in words:
            _, seed = parse(y)
            expected, _ = parse(x, seed)
            assert d.cross_lempel_ziv_complexity(x, y) == pytest.approx(
                expected, abs=1e-14
            )
    assert d.cross_lempel_ziv_complexity("abc", "") == pytest.approx(log2(3))
    assert d.cross_lempel_ziv_complexity("abc", "", method="syntropy") == pytest.approx(
        2 / 3
    )
    with pytest.raises(ValueError):
        d.cross_lempel_ziv_complexity("abc", "ab", method="unknown")


def test_lz78_joint_rates_use_symbols_aligned_in_time():
    data = np.random.default_rng(42).integers(0, 3, size=(4, 170))

    def h(rows):
        return parse(list(zip(*rows)))[0]

    x, y = data[:2]
    hxy = h(data[:2])
    assert d.lempel_ziv_mutual_information(x, y) == pytest.approx(h([x]) + h([y]) - hxy)
    assert d.conditional_lempel_ziv_complexity(x, y) == pytest.approx(hxy - h([y]))
    total = sum(h([row]) for row in data) - h(data)
    dual = sum(h(np.delete(data, i, 0)) for i in range(len(data))) - 3 * h(data)
    assert d.lempel_ziv_total_correlation(data) == pytest.approx(total)
    assert d.lempel_ziv_dual_total_correlation(data) == pytest.approx(dual)
    assert d.lempel_ziv_s_information(data) == pytest.approx(total + dual)
    assert d.lempel_ziv_o_information(data) == pytest.approx(total - dual)
