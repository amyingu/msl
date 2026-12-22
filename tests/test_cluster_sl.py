import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from msl.split_learning.runner import train_formal
from msl.split_learning.scheduling import FixedBudgetGroupRoundRobinScheduler
from msl.split_learning.fusion import slot_mean_pool


class ClusterBaselineTest(unittest.TestCase):
    def test_external_partition_cannot_override_original(self):
        with self.assertRaises(ValueError):
            train_formal('pamap2','isodata',101,Path('.'),Path('.'),predicted_partition={'a':0})

    def test_fixed_budget_training(self):
        for k in (2,4):
            with self.subTest(k=k), tempfile.TemporaryDirectory() as tmp:
                from msl.split_learning.common import ClientState
                clients=[]
                for i in range(30):
                    clients.append(ClientState(str(i),torch.zeros(1,1),torch.zeros(1,dtype=torch.long),
                                               torch.nn.Linear(1,1)))
                groups={str(i):i%k for i in range(30)}
                truth={str(i):(i//10,str(i//10)) for i in range(30)}
                prefix='msl.split_learning.runner.'
                with patch(prefix+'_load_clients',return_value=clients), \
                     patch(prefix+'read_true_modality',return_value=truth), \
                     patch(prefix+'torch.load',return_value={}), \
                     patch(prefix+'test_payload',return_value={'modality_names':['0','1','2']}), \
                     patch(prefix+'FixedBudgetGroupRoundRobinScheduler',side_effect=RuntimeError('captured')) as sched:
                    with self.assertRaisesRegex(RuntimeError,'captured'):
                        train_formal('pamap2','stat_cluster',101,Path(tmp),Path(tmp),'cpu',
                                     predicted_partition=groups)
                    self.assertEqual(sched.call_args.args[1],3)
                    selected=FixedBudgetGroupRoundRobinScheduler(*sched.call_args.args)
                    seen=set()
                    for _ in range(200):
                        ids=selected.sample_round()
                        self.assertEqual(len(set(ids)),3)
                        seen.update(ids)
                    self.assertEqual(seen,set(groups))

    def test_duplicate_and_empty_slots(self):
        x=torch.tensor([[[1.],[3.],[5.]]])
        y=slot_mean_pool(x,torch.ones(1,3,dtype=torch.bool),torch.tensor([0,0,2]),4)
        self.assertEqual(y.flatten().tolist(),[2.,0.,5.,0.])
