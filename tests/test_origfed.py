"""Check that changing evaluation labels cannot change the paired forward pass."""
from types import SimpleNamespace
from unittest import TestCase

import torch

from msl.evaluation.model import evaluate_complete_model


class TestEvaluation(TestCase):
    def test_labels_change_scores_only(self):
        class Encoder(torch.nn.Module):
            def forward(self, x, length):
                return x

        class Server(torch.nn.Module):
            def project(self, x):
                return x

            def forward_projected(self, tokens, mask, groups):
                self.logits = tokens.sum(dim=1)
                return self.logits

        server = Server()
        clients = {c:SimpleNamespace(encoder=Encoder()) for c in ("a","b")}
        data = dict(modality_names=list(clients),modalities={c:torch.eye(2) for c in clients})
        predictions = []
        for labels,accuracy in (([0,1],1.),([1,0],0.)):
            result = evaluate_complete_model(server=server,clients_by_id=clients,
                representative_ids=list(clients),test_payload=dict(data,label=torch.tensor(labels)),
                group_map={"a":0,"b":1},batch_size=2,device="cpu")
            predictions.append(server.logits.clone())
            self.assertEqual(result["accuracy"],accuracy)
        torch.testing.assert_close(*predictions,rtol=0,atol=0)
