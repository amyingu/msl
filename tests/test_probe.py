from unittest import TestCase

import numpy as np

from experiment.alignment.probe_results import permutation


class PermutationTest(TestCase):
    def test_counts_and_correspondence(self):
        y = np.repeat([0,1,2],[5,3,2])
        for same in (True,False):
            for j in range(10):
                p = permutation(y,np.random.default_rng(j),same)
                np.testing.assert_array_equal(np.sort(p),np.arange(len(y)))
                self.assertTrue(np.all(p!=np.arange(len(y))))
                self.assertTrue(np.all((y[p]==y)==same))

    def test_impossible_permutations(self):
        for same in (True,False):
            with self.assertRaises(ValueError):
                permutation(np.array([0,0,1]),np.random.default_rng(1),same)
