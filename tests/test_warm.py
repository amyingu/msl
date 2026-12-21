"""Regression checks for paired initialization, scheduling and transfer costs."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

import torch

from experiment.alignment.reference_fedavg import train_group
from experiment.alignment.warm_prepare import first_epoch, pre, schedule, train
from experiment.alignment.warm_results import overhead


class WarmTest(TestCase):
    def test_two_cycles(self):
        ids = list(range(10))
        rows = schedule(ids, "pamap2", 0, 2, True)
        self.assertEqual(rows, schedule(ids, "pamap2", 0, 2, True))
        self.assertEqual([len(r) for r in rows], [5]*4)
        for i in (0, 2):
            self.assertEqual(sorted(rows[i]+rows[i+1]), ids)
        self.assertEqual(schedule(ids, "pamap2", 0, 2, False), [ids]*4)

    def test_pretraining_replay(self):
        ds = "pamap2"
        indexed = {f"client_{i:03}": (i, dict(
            client_id=f"client_{i:03}", encoder_type="time_series", input_shape=[9,16],
            labels=torch.arange(12), samples=torch.randn(
                12,9,16,generator=torch.Generator().manual_seed(i)))) for i in range(2)}
        ids = sorted(indexed)
        cfg = pre.PRETRAIN_CONFIGS[ds]
        pair = indexed[ids[1]]
        state = first_epoch(ds, pair, "cpu")
        with patch.dict(pre.PRETRAIN_CONFIGS, {ds: replace(cfg, epochs=1)}):
            ref, _ = pre.pretrain_client_encoder(ds, pair[1], pair[0], "cpu")
        torch.testing.assert_close(state, ref.state_dict(), rtol=0, atol=0)
        with patch.dict(pre.PRETRAIN_CONFIGS, {ds: replace(cfg, epochs=4)}):
            ref, _ = train_group(ds, list(indexed.values()), "cpu")
        result, _ = train(ds, indexed, ids, [ids]*4, None, "cpu")
        torch.testing.assert_close(result, ref.state_dict(), rtol=0, atol=0)
        warm, _ = train(ds, indexed, ids, [ids]*4, state, "cpu")
        self.assertTrue(any(not torch.equal(warm[k], t) for k,t in result.items()))

    @patch("experiment.alignment.warm_results.flow")
    def test_uplink_charged_once(self, flow):
        flow.side_effect = lambda w, i, sizes, direction, ready=None: {
            c: size + (ready or {}).get(c, 0) for c,size in sizes.items()}
        record = dict(source="a", encoder_bytes=3, state_bytes=5,
                      history=[dict(ids=["a"], examples=10)]*4)
        for cold in (False, True):
            cost = overhead([record], {"a":10}, {"a":2}, None, 1, random_full=cold)
            upload = 0 if cold else 3
            self.assertEqual(cost["extra_mib"]*2**20, 40+upload)
            self.assertEqual(cost["extra_s"], 44+upload)
