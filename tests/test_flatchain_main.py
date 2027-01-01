import unittest

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "NumPy required for FlatChain")
class TestFlatChainMain(unittest.TestCase):
    def test_empty_and_single(self):
        from experiments.stale.flatchain_main import locate
        self.assertEqual(locate({}, np.zeros((0, 6, 12))), [])
        self.assertEqual(locate({}, np.zeros((1, 6, 12))), [0])

    def test_nonpositive_edges_excluded(self):
        from experiments.stale.flatchain_main import locate
        graph = {"D_re": np.zeros((4, 4)), "M3_lag": np.tri(4, k=-1)}
        z = np.zeros((4, 6, 12))
        z[2, :, 0] = 1
        self.assertEqual(locate(graph, z), [2])

    def test_dynamic_length(self):
        from experiments.stale.flatchain_main import locate
        for weight, expected in ((0., [0]), (2., [0, 1]), (20., list(range(12)))):
            graph = {"D_re": np.tri(16, k=-1), "M3_lag": weight * np.tri(16, k=-1)}
            self.assertEqual(locate(graph, np.zeros((16, 6, 12))), expected)
