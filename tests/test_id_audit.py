from collections import defaultdict
import random
from unittest import TestCase

from experiment.alignment.id_audit import infer
from experiment.alignment.prepare import ownership


class IdAuditTest(TestCase):
    def test_block_permutations(self):
        for q,expected in ((2,16),(3,41472)):
            catalog = defaultdict(list)
            for i,edge in enumerate(ownership(q,10,random.Random(13))):
                for c in edge:
                    catalog[c].extend(range(64*i,64*(i+1)))
            _,stats = infer(catalog)
            self.assertEqual(stats["components"],5)
            self.assertEqual(stats["partitions"],expected)
            self.assertEqual(stats["eligible"],20)

    def test_connected_bipartite(self):
        _,stats = infer({0:[1,2],1:[3,4],2:[1,3],3:[2,4]})
        self.assertEqual(stats["partitions"],1)
        self.assertEqual(stats["eligible"],0)
