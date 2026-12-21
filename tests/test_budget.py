"""Small regression tests for the prefix experiments."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from experiment.alignment.budget_prepare import federated, local, pre
from experiment.alignment.reference_fedavg import train_group
from msl.discovery.fingerprint import class_centroid_distance


class BudgetTest(TestCase):
    def setUp(self):
        self.ds="pamap2"
        self.clients=[(i,dict(client_id=f"client_{i:03}",encoder_type="time_series",
                              input_shape=[9,16],labels=torch.arange(12),
                              samples=torch.randn(12,9,16,generator=torch.Generator().manual_seed(i))))
                      for i in range(2)]

    def test_short_local_matches_independent_fit(self):
        i,c=self.clients[0]
        cfg=pre.PRETRAIN_CONFIGS[self.ds]
        features,encoder=local(self.ds,i,c,torch.device("cpu"))
        for n in (1,3,5):
            with patch.dict(pre.PRETRAIN_CONFIGS,{self.ds:replace(cfg,epochs=n)}):
                ref,_=pre.pretrain_client_encoder(self.ds,c,i,"cpu")
            if n==5:
                torch.testing.assert_close(ref.state_dict(),encoder.state_dict(),rtol=0,atol=0)
            else:
                x,y=pre.latent_table(ref,c,64,"cpu")
                np.testing.assert_array_equal(features[n-1],class_centroid_distance(x,y,12))

    def test_shared_prefix_matches_group_pretraining(self):
        cfg=pre.PRETRAIN_CONFIGS[self.ds]
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for n in (1,4):
                (root/f"local_{n}/encoders").mkdir(parents=True)
            federated(self.ds,self.clients,"cpu",root,[1,4])
            for n in (1,4):
                with patch.dict(pre.PRETRAIN_CONFIGS,{self.ds:replace(cfg,epochs=5-n)}):
                    ref,_=train_group(self.ds,self.clients,"cpu")
                d=torch.load(root/f"local_{n}/encoders/client_000.pt",weights_only=True)
                torch.testing.assert_close(ref.state_dict(),d["state_dict"],rtol=0,atol=0)
