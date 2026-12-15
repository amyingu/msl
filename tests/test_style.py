"""CPU checks for client-local sequence style mixing."""
import unittest

import torch

from msl.split_learning.style import mix_sequence_style


class SequenceStyleTest(unittest.TestCase):
    def test_valid_moments_and_isolated_rng(self):
        x = torch.tensor([[[1., 2., 7.], [2., 4., 7.], [9., 99., 99.]],
                          [[3., 8., 2.], [4., 12., 4.], [5., 16., 6.]]])
        lengths = torch.tensor([2, 3])
        saved, rng = x.clone(), torch.get_rng_state()
        y = mix_sequence_style(x, lengths, torch.Generator().manual_seed(1))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(torch.equal(saved, x))
        self.assertTrue(torch.equal(y[0, 2], torch.zeros(3)))
        self.assertTrue(torch.equal(y[0, :2, 0], x[0, :2, 0]))
        self.assertTrue(torch.equal(y[1], x[1]))
        # First row mixes with the second. Infer its weight from the shifted mean.
        a, b, out = x[0, :2, 1], x[1, :, 1], y[0, :2, 1]
        weight = (out.mean() - a.mean()) / (b.mean() - a.mean())
        self.assertTrue(0 < weight <= .5)
        expected = torch.lerp(a.std(unbiased=False), b.std(unbiased=False), weight)
        torch.testing.assert_close(out.std(unbiased=False), expected)
        torch.testing.assert_close(y[0, :2, 2], (7 - 3 * weight).expand(2))
        x[0, 2] = torch.nan
        self.assertTrue(torch.equal(y, mix_sequence_style(x, lengths, torch.Generator().manual_seed(1))))

    def test_singleton_and_constant_sequences(self):
        x = torch.ones(3, 4, 2, dtype=torch.float16)
        lengths = torch.tensor([1, 2, 4])
        expected = x.masked_fill((torch.arange(4)[None, :] >= lengths[:, None]).unsqueeze(-1), 0.)
        for n in (1, 3):
            y = mix_sequence_style(x[:n], lengths[:n], torch.Generator().manual_seed(0))
            torch.testing.assert_close(y, expected[:n])

    def test_invalid_lengths_and_generator(self):
        x = torch.ones(2, 4, 3)
        for lengths in (None, torch.tensor([2]), torch.tensor([0, 3]),
                        torch.tensor([5, 1]), torch.tensor([2., 2.])):
            with self.assertRaises(ValueError):
                mix_sequence_style(x, lengths, torch.Generator())
        for generator in (None, torch.default_generator):
            with self.assertRaises(ValueError):
                mix_sequence_style(x, torch.tensor([1, 2]), generator)


if __name__ == "__main__":
    unittest.main()
