"""Small CPU checks for client selection using training-side validation."""
import json
import random
from unittest import TestCase
from unittest.mock import patch

import torch

from experiment.alignment.reference_validation import score_client, validation_subjects
from msl.discovery.encoder_pretraining import ClientClassifier, pretrain_client_encoder


class ReferenceValidationTest(TestCase):
    def test_subject_choice_is_independent_of_order_counts_and_rng(self):
        people = torch.arange(1001, 1074)
        prev = random.getstate()
        held = validation_subjects(people)
        self.assertEqual(len(set(held)), 15)
        self.assertEqual(held, validation_subjects(torch.cat([people.flip(0), people[:20]])))
        self.assertEqual(prev, random.getstate())
        self.assertEqual(len(validation_subjects(torch.arange(6))), 1)
        with self.assertRaises(ValueError):
            validation_subjects(torch.ones(5))

    def test_proxy_matches_training_only_encoder_and_scores_each_held_row(self):
        subjects = torch.tensor([10, 30, 20, 30, 10, 20, 30, 20])
        client = dict(client_id="client_003", encoder_type="time_series", input_shape=[9, 10],
                      samples=torch.randn(8, 9, 10, generator=torch.Generator().manual_seed(10)),
                      labels=torch.tensor([0, 1, 1, 2, 0, 1, 0, 0]),
                      sequence_lengths=torch.arange(3, 11))
        fitted = dict(client)
        for k in ("samples", "labels", "sequence_lengths"):
            fitted[k] = client[k][subjects != 30]
        reference, _ = pretrain_client_encoder("pamap2", fitted, 3, "cpu")
        proxies = []

        def capture(ds, payload):
            proxies.append(ClientClassifier(ds, payload))
            return proxies[-1]

        with patch("experiment.alignment.reference_validation.ClientClassifier", capture):
            score = score_client("pamap2", 3, client, subjects, "cpu", held_out=[30, 40])
        self.assertEqual(score, json.loads(json.dumps(score)))
        self.assertEqual((score["seed"], score["epochs"], score["steps"]), (45, 5, 5))
        self.assertEqual((score["train_subjects"], score["held_subjects"]), (2, 1))
        self.assertEqual((score["train_rows"], score["validation_rows"]), (5, 3))
        self.assertFalse(proxies[0].training)
        torch.testing.assert_close(proxies[0].encoder.state_dict(), reference.state_dict(), rtol=0, atol=0)
        mask = subjects == 30
        with torch.inference_mode():
            predicted = proxies[0](client["samples"][mask], client["sequence_lengths"][mask]).argmax(1)
        self.assertEqual(score["correct"], int((predicted == client["labels"][mask]).sum()))
        self.assertEqual(score["accuracy"], score["correct"] / 3)

    def test_reject_misaligned_subjects_and_empty_sides(self):
        client = dict(labels=torch.arange(3))
        for people, held in (([1], [1]), ([1, 2, 3], [4]), ([1, 2, 3], [1, 2, 3])):
            with self.assertRaises(ValueError):
                score_client("pamap2", 0, client, torch.tensor(people), "cpu", held_out=held)
