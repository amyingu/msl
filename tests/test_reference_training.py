"""Pairing, reference selection and complete propagation through initialization."""
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from experiment.alignment.reference_results import paired, summarize
from experiment.alignment.reference_train import POLICIES, choose, distances
from msl.protocol import DATASETS
from msl.split_learning.aggregation import initialize_reference_encoders
from msl.split_learning.alignment import SampleIdBinder
from msl.split_learning.runner import train_formal
from tests.test_encoder_ablation import _fixture


class ReferenceTrainingTest(TestCase):
    groups = {"c": 0, "b": 0, "a": 0, "e": 1, "d": 1}

    def test_distances_are_groupwise_and_ties_use_lowest_client_id(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "fingerprint.csv"
            path.write_text("client_id,d1,d2\nb,0,-1\na,0,-5\nc,0,0\ne,10,0\nd,20,0\n")
            d = distances(path, self.groups)
            self.assertEqual(d, dict(a=3., b=1., c=2., d=5., e=5.))
            path.write_text("client_id,d1,d2\na,0,0\n")
            with self.assertRaises(ValueError):
                distances(path, self.groups)
        for mode in ("first", "fedavg"):
            self.assertEqual(choose(self.groups,"d",0,101,mode,{},{}), {0:"a",1:"d"})
        self.assertEqual(choose(self.groups,"d",0,101,"centroid",d,{}), {0:"b",1:"d"})
        scores = dict(a=.3, b=.3, c=.4, d=.6, e=.7)
        self.assertEqual(choose(self.groups,"d",0,101,"validation",{},scores), {0:"c",1:"e"})
        scores["e"] = .6
        self.assertEqual(choose(self.groups,"d",0,101,"validation",{},scores), {0:"c",1:"d"})
        scores["c"] = float("nan")
        with self.assertRaises(ValueError):
            choose(self.groups,"d",0,101,"validation",{},scores)

    def test_random_choice_cannot_reset_or_advance_training_rng(self):
        state = random.getstate()
        for seed in (101, 202, 303):
            refs = choose(self.groups,"d",1,seed,"random",{}, {})
            other = dict(reversed(list(self.groups.items())))
            self.assertEqual(refs, choose(other,"d",1,seed,"random",{}, {}))
            self.assertTrue(all(self.groups[c] == g for g,c in refs.items()))
        self.assertEqual(random.getstate(), state)

    def test_custom_reference_propagates_every_buffer_and_parameter(self):
        def start():
            clients = {}
            for i,c in enumerate(sorted(self.groups)):
                model = torch.nn.BatchNorm1d(4)
                for t in model.state_dict().values():
                    t.fill_(i+1)
                clients[c] = SimpleNamespace(encoder=model, optimizer=SimpleNamespace(state={"x":1}))
            return clients
        for refs in (None, {0:"c",1:"e"}):
            clients = start()
            result = initialize_reference_encoders(clients, self.groups, reference_ids=refs)
            sources = refs or {0:"a",1:"d"}
            for c,g in self.groups.items():
                src = sources[g]
                value = sorted(self.groups).index(src)+1
                self.assertEqual(src, result["clusters"][g]["reference_client_id"])
                self.assertEqual(bool(clients[c].optimizer.state), c==src)
                for t in clients[c].encoder.state_dict().values():
                    self.assertTrue(torch.all(t==value))
        for invalid in ({}, {0:"a"}, {0:"d",1:"a"}, {0:"a",1:"e",2:"z"}):
            clients = start()
            with self.assertRaises(ValueError):
                initialize_reference_encoders(clients, self.groups, reference_ids=invalid)
            self.assertTrue(all(c.optimizer.state for c in clients.values()))

    def test_effect_sign_missing_pair_and_changed_draws(self):
        rows = [dict(dataset="d",fold=0,seed=s,policy=p,batch_sha256=str(s),plan_sha256="same",
                     accuracy_pct=70+s+i,macro_f1_pct=60+s-i,accuracy_20_pct=55,accuracy_100_pct=61)
                for s in (1,2,3) for i,p in enumerate(POLICIES)]
        with patch("experiment.alignment.reference_results.PANELS", {"d":1}), \
                patch("experiment.alignment.reference_results.SEEDS", (1,2,3)):
            _, effects, _ = summarize(rows)
            item = next(r for r in effects if r["treatment"]=="fedavg" and r["reference"]=="first")
            self.assertEqual((item["accuracy_pp"],item["macro_f1_pp"],item["wins"]), (4,-4,3))
            with self.assertRaises(ValueError):
                summarize(rows[:-1])
            with self.assertRaises(ValueError):
                summarize(rows + rows[:1])
        for k in ("batch_sha256", "plan_sha256"):
            with self.assertRaises(ValueError):
                paired([rows[0]], [dict(rows[1], **{k:"bad"})])

    def test_aligned_reference_override_matches_explicit_weight_copy(self):
        with TemporaryDirectory() as tmp, patch.dict(DATASETS["uci_har"], batch_size=6):
            src = Path(tmp)
            _fixture(src / "uci_har")
            plan = (("c0","c2"), ("c1","c3")) * 2
            ids = {f"c{i}": [f"{i%2}-{j}" for j in range(12)] for i in range(4)}

            def replay(name, refs=None):
                sampler = SampleIdBinder(6, 101, ids)
                curve = train_formal("uci_har", "isodata", 101, src, src / name, "cpu",
                                     rounds=4, eval_every=2, selection_plan=plan,
                                     reference_ids=refs, sample_binder=sampler)
                self.assertEqual(sampler.matched_rows, 24)
                return curve.read_bytes(), sampler.batch_digest.hexdigest(), torch.get_rng_state().tolist()

            baseline = replay("baseline")
            self.assertEqual(baseline, replay("explicit", {0:"c0",1:"c2"}))
            alternate = replay("alternate", {0:"c1",1:"c3"})
            self.assertEqual(baseline[1:], alternate[1:])
            folder = src / "uci_har/encoders"
            for i in (1,3):
                shutil.copyfile(folder / f"c{i}.pt", folder / f"c{i-1}.pt")
            self.assertEqual(alternate, replay("copied"))
