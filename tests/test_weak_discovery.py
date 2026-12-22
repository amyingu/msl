import unittest
import numpy as np
from msl.discovery.fingerprint import class_pair_columns
from experiment.weak_formal.benchmark import variants, predict


class DiscoveryTest(unittest.TestCase):
    def test_equal_width_and_matched_noise(self):
        x = np.arange(60, dtype=np.float32).reshape(10, 6)
        v = variants(x, class_pair_columns(4), 101)
        np.testing.assert_array_equal(v['adjacent'], x[:, [0, 3, 5]])
        self.assertEqual(v['adjacent'].shape, v['subset'].shape)
        np.testing.assert_allclose(2*(v['noise_05']-x), v['noise_10']-x, atol=1e-5)

    def test_unknown_k(self):
        x = np.r_[np.zeros((10, 2)), np.ones((10, 2))]
        x += np.random.default_rng(101).normal(0, .01, x.shape)
        for method in ('kmeans_sil', 'ward_sil'):
            y = predict('pamap2', x, method, 101)
            self.assertEqual(len(set(y)), 2)
            self.assertTrue(np.all(y[:10] == y[0]))
            self.assertTrue(np.all(y[10:] != y[0]))
