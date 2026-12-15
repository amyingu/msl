"""Causality and alignment checks for the dialogue-only IEMOCAP diagnostic."""
import math
from unittest import TestCase

import torch

from msl.split_learning.context import Turn, context_scores


class ContextScoresTest(TestCase):
    def setUp(self):
        self.turns = [
            Turn(1, "a", "a", 4, 6),  # target
            Turn(1, "a", "a", 0, 2),  # completed one half-life before the target
            Turn(1, "a", "a", 3, 5),  # overlaps
            Turn(1, "a", "a", 7, 9),  # future
            Turn(1, "b", "a", 0, 1),  # different dialogue
            Turn(2, "a", "a", 0, 1),  # different session
            Turn(1, "a", "b", 1, 4),  # other speaker, ends exactly at target start
        ]
        self.logits = torch.tensor([[.1, .2], [math.log(3), 0], [9., 1.], [30., -10.],
                                    [20., -20.], [1., 2.], [0., math.log(3)]], dtype=torch.double)

    def score(self, values, turns, same=True):
        return context_scores(values, turns, half_life_s=2., same_speaker=same)

    def test_half_life_and_group_boundary(self):
        z, n = self.score(self.logits, self.turns)
        self.assertEqual(int(n[0]), 1)
        self.assertTrue(torch.equal(z[n == 0], self.logits[n == 0]))
        expected = self.logits[0] + torch.tensor([1.75, 1.25], dtype=torch.double).log()
        torch.testing.assert_close(z[0], expected)
        all_z, all_n = self.score(self.logits, self.turns, same=False)
        self.assertEqual(int(all_n[0]), 2)
        expected = self.logits[0] + torch.tensor([2.25, 2.75], dtype=torch.double).log()
        torch.testing.assert_close(all_z[0], expected)

    def test_overlap_future_and_other_groups_cannot_change_current_prediction(self):
        z, _ = self.score(self.logits, self.turns)
        changed = self.logits.clone()
        changed[2:] *= -10
        other, _ = self.score(changed, self.turns)
        self.assertTrue(torch.equal(z[0], other[0]))
        subset, _ = self.score(self.logits[:2], self.turns[:2])
        self.assertTrue(torch.equal(z[0], subset[0]))
        perm = [6, 2, 3, 5, 1, 4, 0]
        shuffled, _ = self.score(self.logits[perm], [self.turns[i] for i in perm])
        torch.testing.assert_close(shuffled, z[perm])

    def test_dictionary_keys_are_opaque_and_evidence_is_not_recursive(self):
        turns = [Turn(1, "x", "a", i, i + 1) for i in range(3)]
        z = self.logits[:3]
        raw = z.softmax(-1)
        updated, counts = self.score(z, turns)
        self.assertEqual(counts.tolist(), [0, 1, 2])
        expected = z[2] + torch.log1p(2 * (raw[0] * 2. ** -.5 + raw[1]))
        torch.testing.assert_close(updated[2], expected)
        other, _ = self.score(z, [Turn(10, "opaque", "renamed", i, i + 1) for i in range(3)])
        self.assertTrue(torch.equal(updated, other))

    def test_reject_invalid_metadata_and_scores(self):
        for start, end in ((1., 1.), (2., 1.), (float("nan"), 1.), (0., float("inf"))):
            with self.assertRaises(ValueError):
                Turn(1, "x", "a", start, end)
        with self.assertRaises(ValueError):
            self.score(self.logits[:-1], self.turns)
        with self.assertRaises(ValueError):
            context_scores(self.logits, self.turns, half_life_s=0., same_speaker=True)
        with self.assertRaises(ValueError):
            self.score(self.logits * float("nan"), self.turns)
