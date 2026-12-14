"""Check first imports before test collection can populate sys.modules."""

import subprocess
import sys
from textwrap import dedent


def _fresh(source):
    subprocess.run([sys.executable, "-c", dedent(source)], check=True)


def test_package_inspection_and_citation_do_not_load_estimators():
    _fresh(
        """
        import sys
        before = set(sys.modules)
        import nthwise

        assert set(nthwise.__all__) <= set(dir(nthwise))
        assert not hasattr(nthwise, "nonexistent_estimator")
        assert "__version__" not in vars(nthwise)
        assert "nthwise.citation" not in sys.modules

        from nthwise import __version__, cite
        from importlib.metadata import version
        assert __version__ == version("nthwise")
        assert __version__ in cite("text")
        assert cite is nthwise.citation.cite
        assert vars(nthwise)["cite"] is cite
        added = set(sys.modules) - before
        assert added.isdisjoint({"numpy", "scipy", "networkx", "nthwise._core"})
        """
    )


def test_discrete_mmi_does_not_load_unrelated_estimators_or_graphs():
    _fresh(
        """
        import sys
        before = set(sys.modules)
        from nthwise.discrete import partial_information_decomposition
        import nthwise

        xor = {(a, b, a ^ b): 0.25 for a in range(2) for b in range(2)}
        _, atoms = partial_information_decomposition((0, 1), (2,), xor, "mmi")
        assert atoms[((0, 1),)] == 1.0
        assert nthwise.discrete.partial_information_decomposition is partial_information_decomposition
        added = set(sys.modules) - before
        assert added.isdisjoint({"scipy", "networkx", "nthwise.knn", "nthwise.lattices",
                                 "nthwise.gaussian", "nthwise.neural", "nthwise.mixed"})
        """
    )


def test_knn_and_graph_helpers_load_their_own_dependencies():
    _fresh(
        """
        import sys
        before = set(sys.modules)
        from nthwise import knn
        import numpy as np

        data = np.array([[0., 1., 0., 1., 0., 1.]])
        assert knn.sample_entropy((0,), data, m=2, r=0.0) == 0.0
        assert "utils" in dir(knn)
        assert (set(sys.modules) - before).isdisjoint({"scipy", "networkx", "nthwise.knn.utils"})

        tree, _, _ = knn.utils.build_tree_and_get_distances(data, k=1)
        from scipy.spatial import cKDTree
        assert isinstance(tree, cKDTree)
        assert "networkx" not in set(sys.modules) - before

        from nthwise import lattices
        graph = lattices.load_lattice(2)
        assert "networkx" in sys.modules
        assert len(graph) == 4
        """
    )


def test_star_import_resolves_all_public_names():
    _fresh(
        """
        import nthwise
        from nthwise import *

        for name in nthwise.__all__:
            assert globals()[name] is getattr(nthwise, name)
        """
    )
