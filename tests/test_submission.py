"""Regression checks for the isolated fusion ablation and the extra device controls."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from experiment.submission.discovery import partition
from experiment.submission.sensitivity import matchings
from msl.d2d.clock import StageCost, plan_scheduled_help
from msl.d2d.physics import load_config
from msl.d2d.wireless import assign_physical_world
from msl.models.server import Stage3Server
from msl.split_learning.fusion import UniformMeanFusion
from msl.split_learning.runner import train_formal
from tests.test_encoder_ablation import _fixture


class SubmissionTest(unittest.TestCase):
    def test_fusion_only(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _fixture(root/"uci_har")
            states, selected = [], []
            actual = Stage3Server.forward_projected

            def inspect(server, tokens, mask, groups, prototypes=None):
                if not states or len(states) == 1 and isinstance(server.fusion, UniformMeanFusion):
                    states.append({k:v.clone() for k,v in server.state_dict().items() if not k.startswith("fusion.")})
                if server.training:
                    selected.append(groups.tolist())
                return actual(server,tokens,mask,groups,prototypes)

            with patch.object(Stage3Server, "forward_projected", inspect):
                for method in ("isodata", "isodata_mean"):
                    train_formal("uci_har",method,101,root,root/"results","cpu",rounds=4,eval_every=2)
            self.assertEqual(len(states),2)
            self.assertTrue(all(torch.equal(t, states[1][k]) for k,t in states[0].items()))
            self.assertEqual(selected[:4],selected[4:])

    def test_dirichlet_keeps_all_indices_and_missing_classes(self):
        labels = torch.arange(600)%6
        for mode in ["baseline","dir1","dir0.1"]:
            groups = partition(labels,10,42,mode)
            self.assertEqual(torch.cat(groups).sort().values.tolist(), list(range(600)))
            if mode=="dir0.1":
                self.assertTrue(any(labels[g].unique().numel()<6 for g in groups))

    def test_middle_cut_and_exhaustive(self):
        from dataclasses import replace
        ids=["a","b"]
        w=assign_physical_world(ids,101,load_config(),dataset="validation")
        w=replace(w,frequency_hz={"a":2e9,"b":3e8},positions_m={"a":(1000.,0.),"b":(1001.,0.)},
                  d2d_edges=(("a","b"),))
        stages={cid:[StageCost(i,str(i),x,x,32,32,100) for i,x in enumerate([1e6,1e6,9e6,4e6])] for cid in ids}
        self.assertEqual(len(list(matchings(ids,w,stages))),7)
        _,_,plans,_=plan_scheduled_help(ids,stages,dict.fromkeys(ids,32),w,1,middle_cut_only=True)
        self.assertEqual([p.cut for p in plans],[1])
