"""Synthetic CPU checks of calibration and label-free group fusion."""
import math
import unittest

import torch

from msl.models.encoders import LATENT_DIM
from msl.split_learning.group_heads import GroupHeadServer
from msl.split_learning.reliability import RULES, fit_calibration, fuse
from experiment.iemocap_reliability import cross_fit, session4_folds


class ReliabilityTest(unittest.TestCase):
    def test_dialog_cross_fit_excludes_entire_held_out_dialog(self):
        metadata = [dict(dialog_id=str(i), label=c, session_id=4) for i in range(10) for c in range(4)]
        labels = torch.arange(40) % 4
        logits = [torch.randn(40, 3, 4, generator=torch.Generator().manual_seed(17))]
        folds = session4_folds(metadata, labels)
        for train, val in folds:
            self.assertFalse(torch.isin(train // 4, val // 4).any())
        outputs, _ = cross_fit(logits, labels, folds)
        changed = labels.clone()
        held_out = folds[0][1]
        changed[held_out] = (changed[held_out] + 1) % 4
        other, _ = cross_fit(logits, changed, folds)
        for rule in RULES:
            torch.testing.assert_close(outputs[rule][:, held_out], other[rule][:, held_out])
        with self.assertRaisesRegex(ValueError, "coverage"):
            cross_fit(logits, labels, folds[:-1])

    def test_optional_eval_policy_and_video_control(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(11)
            server = GroupHeadServer(4, 3)
            x = torch.randn(6, 3, LATENT_DIM, requires_grad=True)
            present = torch.ones(6, 3, dtype=torch.bool)
            groups = torch.tensor([2, 0, 1])
            raw = server(x, present, groups)
            calibration = dict(beta=[.7, .1, .8], skill=[.3, .02, .25])
            server.set_inference_rule("guard", calibration)
            torch.testing.assert_close(server(x, present, groups), raw)
            server.eval()
            scores, active = server.group_scores(server.project(x), present, groups)
            torch.testing.assert_close(server(x, present, groups), fuse(scores, active, "guard", calibration))
            server.set_inference_rule(None)
            torch.testing.assert_close(server(x, present, groups), raw)
            server.train()
            server.excluded_slot = 1
            _, loss = server.supervised_fusion(x, present, groups, torch.arange(6) % 4, torch.nn.CrossEntropyLoss())
            loss.backward()
            self.assertTrue((x.grad[:, 2] == 0).all())
            self.assertTrue((x.grad[:, :2].norm(dim=-1) > 0).all())

    def test_calibration_known_optimum_and_class_balance(self):
        labels = torch.tensor([0] * 4 + [1] * 4)
        # Class accuracies are 100% and 50%. A constant logit margin
        # of two gives sigmoid(2 * beta) = .75 at the balanced optimum.
        predicted = torch.tensor([0] * 6 + [1] * 2)
        choices = torch.stack((predicted, 1 - predicted, labels), 1)
        scores = 2. * torch.nn.functional.one_hot(choices, 2)
        fit = fit_calibration(scores, labels)
        self.assertAlmostEqual(fit["beta"][0], math.log(3) / 2)
        self.assertAlmostEqual(fit["beta"][1], .05)
        self.assertAlmostEqual(fit["beta"][2], 4.)
        loss = -.75 * math.log(.75) - .25 * math.log(.25)
        self.assertAlmostEqual(fit["skill"][0], 1 - loss / math.log(2))
        self.assertEqual(fit["skill"][1], 0.)
        self.assertGreater(fit["skill"][2], fit["skill"][0])
        # Repeating just the first class must not change balanced NLL.
        indices = list(range(8)) + list(range(4)) * 3
        repeated = fit_calibration(scores[indices], labels[indices])
        for key in ("beta", "skill"):
            torch.testing.assert_close(torch.tensor(fit[key]), torch.tensor(repeated[key]))

    def test_entropy_replays_original_head_server(self):
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(7)
            server = GroupHeadServer(4, 3).eval()
            x = torch.randn(4, 3, LATENT_DIM)
            groups = torch.tensor([2, 0, 1])
            mask = torch.tensor([[1, 1, 1], [0, 1, 1], [1, 0, 1], [0, 0, 1]], dtype=torch.bool)
            scores, present = server.group_scores(server.project(x), mask, groups)
            torch.testing.assert_close(fuse(scores, present, "entropy"), server(x, mask, groups),
                                       rtol=0., atol=0.)

    def test_permutation_and_missing_groups(self):
        scores = torch.randn(3, 3, 4, generator=torch.Generator().manual_seed(42))
        present = torch.tensor([[1, 1, 1], [1, 0, 1], [0, 1, 0]], dtype=torch.bool)
        cal = dict(beta=[.4, 1., 1.2], skill=[.1, .5, .8])
        order = [2, 0, 1]
        reordered = {key: [values[i] for i in order] for key, values in cal.items()}
        changed = scores.clone()
        changed[~present] = torch.nan
        for rule in RULES:
            with self.subTest(rule=rule):
                expected = fuse(scores, present, rule, cal)
                actual = fuse(changed[:, order], present[:, order], rule, reordered)
                torch.testing.assert_close(actual, expected)

    def test_guard_only_attenuates_strictly_weaker_dissenter(self):
        scores = torch.tensor([[[0., 8., 0.], [2., 0., 0.], [2., 0., 0.]]]).repeat(4, 1, 1)
        scores[1, 2] = torch.tensor([0., 0., 2.])  # No consensus
        scores[2, 1] = scores[2, 0]  # Strongest dissents
        present = torch.ones(4, 3, dtype=torch.bool)
        present[3, 2] = False
        cal = dict(beta=[1.] * 3, skill=[.25, .64, 1.])
        base = fuse(scores, present, "quality", cal)
        guarded = fuse(scores, present, "guard", cal)
        torch.testing.assert_close(base[0], torch.tensor([3.6, 4., 0.]))
        torch.testing.assert_close(guarded[0], torch.tensor([3.6, 1., 0.]))
        torch.testing.assert_close(guarded[1:], base[1:])
        tied = dict(beta=[1.] * 3, skill=[.25, .25, 1.])
        torch.testing.assert_close(fuse(scores, present, "guard", tied), fuse(scores, present, "quality", tied))

    def test_invalid_calibration_and_masks(self):
        scores = torch.zeros(4, 3, 4)
        present = torch.ones(4, 3, dtype=torch.bool)
        with self.assertRaises(ValueError):
            fit_calibration(scores, torch.tensor([0, 1, 2, 2]))
        with self.assertRaises(ValueError):
            fit_calibration(scores, torch.tensor([-1, 1, 2, 3]))
        with self.assertRaises(ValueError):
            fit_calibration(scores + torch.nan, torch.arange(4))
        with self.assertRaises(ValueError):
            fuse(scores + torch.inf, present, "entropy")
        with self.assertRaises(ValueError):
            fuse(scores, present, "temperature")
        for beta, skill in (([1., 1.], [.1] * 3), ([0.] * 3, [.3] * 3),
                            ([1.] * 3, [1.1] * 3), ([1.] * 3, [math.nan] * 3)):
            with self.assertRaises(ValueError):
                fuse(scores, present, "quality", dict(beta=beta, skill=skill))
        with self.assertRaises(ValueError):
            fuse(scores[:, :2], present[:, :2], "guard", dict(beta=[1.] * 2, skill=[.5] * 2))
        present[0] = False
        with self.assertRaises(ValueError):
            fuse(scores, present, "entropy")


if __name__ == "__main__":
    unittest.main()
