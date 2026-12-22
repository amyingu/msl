import unittest

import numpy as np
import torch
from scipy.spatial.distance import pdist

from experiment.weak_formal.representations import compact, statistics


class RepresentationTest(unittest.TestCase):
    def test_padding_and_axis(self):
        x = torch.tensor([[[1.,3.,99.],[2.,6.,88.]]])
        a = statistics(dict(samples=x,sequence_lengths=torch.tensor([2])),False)
        b = statistics(dict(samples=x[:,:,:2].transpose(1,2)),True)
        np.testing.assert_allclose(a,b)
        np.testing.assert_allclose(a[0,0],[2,1,np.sqrt(5),2])

    def test_pairwise_distances(self):
        x = np.random.default_rng(202).normal(size=(20,11000)).astype(np.float32)
        np.testing.assert_allclose(pdist(x),pdist(compact(x)),rtol=1e-6)
