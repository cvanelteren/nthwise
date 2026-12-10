"""
Head-to-head correctness verification of `jointly` against `dit` (James, Ellison &
Crutchfield 2018) across multivariate information measures, connected information,
and Partial Information Decomposition (I_min, I_mmi, I_pm, I_sx, I_dep).

Skips automatically if `dit` is not installed in the active Python environment.
"""

import numpy as np
import pytest
import jointly as jt
import jointly.discrete.distributions as dd

dit = pytest.importorskip("dit")
import dit.multivariate as dm
import dit.pid as dpid
from dit.profiles import ConnectedInformations as DitConnectedInformations


def _to_dit(dist: dict[tuple[int, ...], float]) -> "dit.Distribution":
    return dit.Distribution(["".join(str(x) for x in k) for k in dist.keys()], list(dist.values()))


def _dit_pid_map(pid_obj) -> dict[tuple[tuple[int, ...], ...], float]:
    return {tuple(tuple(x) for x in node): float(pid_obj[node]) for node in pid_obj._lattice}


@pytest.mark.parametrize(
    "dist",
    [dd.XOR_DIST, dd.AND_DIST, dd.GIANT_BIT, dd.RANDOM_DIST_3, dd.RANDOM_DIST_4],
)
def test_dit_multivariate_measures_exact_match(dist):
    d = _to_dit(dist)
    assert abs(jt.discrete.shannon_entropy(dist)[1] - float(dit.shannon.entropy(d))) < 1e-12
    assert abs(jt.discrete.total_correlation(dist)[1] - float(dm.total_correlation(d))) < 1e-12
    assert abs(jt.discrete.dual_total_correlation(dist)[1] - float(dm.dual_total_correlation(d))) < 1e-12
    assert abs(jt.discrete.o_information(dist)[1] - float(dm.o_information(d))) < 1e-12
    assert abs(jt.discrete.s_information(dist)[1] - float(dm.s_information(d))) < 1e-12
    assert abs(jt.discrete.co_information(dist)[1] - float(dm.coinformation(d))) < 1e-12
    assert abs(jt.discrete.tse_complexity(dist, num_samples=100) - float(dm.tse_complexity(d))) < 1e-12


def test_dit_connected_information_exact_match():
    for dist in (dd.RANDOM_DIST_3, dd.RANDOM_DIST_4):
        d = _to_dit(dist)
        ci_jt = jt.discrete.connected_information(dist)
        ci_dit = [float(v) for k, v in sorted(DitConnectedInformations(d).profile.items()) if k >= 2]
        np.testing.assert_allclose(ci_jt, ci_dit, atol=1e-5)


@pytest.mark.parametrize(
    "rf,dit_cls",
    [
        ("mmi", dpid.PID_MMI),
        ("imin", dpid.PID_WB),
        ("ipm", dpid.PID_PM),
        ("isx", dpid.PID_SX),
    ],
)
def test_dit_pid_exact_match_2_and_3_sources(rf, dit_cls):
    for dist, inputs, target in [
        (dd.AND_DIST, (0, 1), (2,)),
        (dd.XOR_DIST, (0, 1), (2,)),
        (dd.RANDOM_DIST_3, (0, 1), (2,)),
        (dd.RANDOM_DIST_4, (0, 1, 2), (3,)),
    ]:
        d = _to_dit(dist)
        _, jt_pid = jt.discrete.partial_information_decomposition(inputs, target, dist, rf)
        dit_pid = _dit_pid_map(dit_cls(d))
        for atom, val in jt_pid.items():
            assert abs(val - dit_pid[atom]) < 1e-10, f"{rf} mismatch at {atom}: {val} vs {dit_pid[atom]}"


def test_dit_idep_exact_match():
    for dist in (dd.AND_DIST, dd.XOR_DIST, dd.GIANT_BIT, dd.RANDOM_DIST_3):
        d = _to_dit(dist)
        jt_dep = jt.discrete.idep_partial_information_decomposition(((0,), (1,)), (2,), dist)
        dit_dep = dpid.PID_dep(d)
        assert abs(jt_dep["red"] - float(dit_dep[((0,), (1,))])) < 1e-4
        assert abs(jt_dep["unq0"] - float(dit_dep[((0,),)])) < 1e-4
        assert abs(jt_dep["unq1"] - float(dit_dep[((1,),)])) < 1e-4
        assert abs(jt_dep["syn"] - float(dit_dep[((0, 1),)])) < 1e-4
