"""Synthetic checks for causal, byte-limited IEMOCAP offloading."""
from dataclasses import replace
import random
from unittest import TestCase

from msl.d2d.adaptive import (
    DECISION_BYTES, REPORT_BYTES, Proposal, TrafficBudget, checkpoint_upload, control_cost,
    handoff, packed_stages, propose,
)
from msl.d2d.clock import StageCost, neural_trace
from msl.d2d.physics import load_config
from msl.d2d.wireless import (
    LinkFlow, assign_physical_world, simulate_client_server_flows, simulate_d2d_flows,
)


def physical_world():
    ids = list("abcde")
    original = assign_physical_world(ids, 101, load_config(), dataset="validation")
    return replace(original, frequency_hz=dict(a=3e8, b=2e9, c=1e9, d=1.5e9, e=1e9),
                   positions_m={c: (1000. + i, 0.) for i, c in enumerate(ids)},
                   d2d_edges=(("a", "b"),))


class HandoffTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = physical_world()
        cls.groups = dict(a=0, b=0, c=1, d=1, e=2)
        cls.sizes = dict(a=1024, b=1024, c=2048, d=2048, e=4096)

    def test_checkpoint_closes_then_restarts_server_state(self):
        result = handoff(None, "bde", self.groups, self.sizes, self.world, 11)
        self.assertEqual((result.direct, result.peer_bytes, result.saved_bytes), ((), 0, 0))
        self.assertEqual(result.server_bytes, 7168)
        upload = checkpoint_upload(self.world, "ace", self.sizes, 10)
        relay = handoff("ace", "bde", self.groups, self.sizes, self.world, 11, direct=False)
        self.assertEqual((relay.server_bytes, relay.saved_bytes, relay.peer_bytes), (14336, 0, 0))
        self.assertAlmostEqual(upload + result.seconds, relay.seconds)

    def test_mixed_handoff_pairs_by_group_and_charges_the_correct_round(self):
        # a -> b is direct, c -> d uses the server, e retains its state.
        result = handoff("cea", "bde", self.groups, self.sizes, self.world, 5)
        self.assertEqual(result.direct, (("a", "b"),))
        self.assertEqual(result.peer_bytes, 1024 + 128)
        self.assertEqual(result.server_bytes, 2 * 2048)
        self.assertEqual(result.saved_bytes, 1024 - 128 + 2 * 4096)
        upload = LinkFlow("u", "c", "server", 0., 2048)
        download = LinkFlow("d", "server", "d", 0., 2048)
        direct = LinkFlow("p", "a", "b", 0., 1152)
        expected = (simulate_client_server_flows(self.world, [upload], 4, "uplink")["u"]
                    + simulate_d2d_flows(self.world, [direct])["p"]
                    + simulate_client_server_flows(self.world, [download], 5, "downlink")["d"])
        self.assertAlmostEqual(result.seconds, expected, places=12)

    def test_local_reuse_and_wire_header_break_even(self):
        reuse = handoff("ace", "eca", self.groups, self.sizes, self.world, 2)
        self.assertEqual((reuse.seconds, reuse.saved_bytes), (0, 14336))
        sizes = dict(self.sizes, a=128, b=128)
        tiny = handoff("ace", "bce", self.groups, sizes, self.world, 2)
        self.assertEqual((tiny.direct, tiny.server_bytes, tiny.peer_bytes), ((), 256, 0))

    def test_malformed_panels_are_rejected(self):
        for previous, selected, r in (("ace", "bde", 1), ("aae", "bde", 2), (None, "abd", 1)):
            with self.assertRaises(ValueError):
                handoff(previous, selected, self.groups, self.sizes, self.world, r)
        with self.assertRaises(ValueError):
            handoff("ace", "bde", self.groups, dict(self.sizes, b=512), self.world, 2)


def job(wire_bytes, saving):
    return Proposal("a", "b", 0, 1., 0., wire_bytes, saving)


class TrafficBudgetTest(TestCase):
    def test_control_before_data_and_no_borrowing(self):
        budget = TrafficBudget(period=1)
        self.assertEqual((REPORT_BYTES, DECISION_BYTES, budget.control), (8, 32, 120))
        self.assertEqual(budget.admit(119, job(1, 1)), (False, False))
        self.assertEqual(budget.balance, 119)
        self.assertEqual(budget.admit(1, job(1, 1)), (True, False))
        self.assertEqual(budget.admit(120, None), (True, False))
        self.assertEqual(budget.admit(121, job(1, 1)), (True, True))
        self.assertEqual(budget.balance, 0)

    def test_history_reserves_for_more_seconds_per_byte(self):
        # The recent proposal saves fewer seconds in absolute terms, but
        # delivers more benefit per byte than the large affordable one.
        high, low = job(600, 6), job(1000, 7)
        for period, decisions in ((1, [False, True, False]), (2, [False, False, True])):
            budget = TrafficBudget(period=period)
            result = [budget.admit(credit, proposal) for credit, proposal in
                      ((120, high), (1120, low), (120, high))]
            self.assertEqual(result, [(True, accepted) for accepted in decisions])

    def test_every_prefix_respects_realized_savings(self):
        randomizer = random.Random(207)
        for period in (1, 10, 20):
            budget = TrafficBudget(period)
            balance = 0
            for _ in range(500):
                saved = randomizer.randrange(900)
                proposal = job(randomizer.randrange(1, 1001), randomizer.uniform(1, 20))
                poll, accepted = budget.admit(saved, proposal)
                self.assertEqual(poll, balance + saved >= 120)
                self.assertFalse(accepted and not poll)
                balance += saved - 120 * poll - proposal.wire_bytes * accepted
                self.assertEqual(budget.balance, balance)
                self.assertGreaterEqual(balance, 0)

    def test_invalid_data_never_creates_credit(self):
        with self.assertRaises(ValueError):
            TrafficBudget(period=0)
        budget = TrafficBudget(period=3)
        for saved, request in ((-1, None), (120.5, None), (120, job(1, float("nan"))),
                               (120, job(0, 1)), (120, job(12, 0))):
            with self.assertRaises(ValueError):
                budget.admit(saved, request)
            self.assertEqual(budget.balance, 0)


class PackedProposalTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = physical_world()
        cls.ids = list("abc")
        cls.conv = StageCost(0, "conv", 1e4, 1e4, 8200, 8192, 100_000)
        cls.proj = StageCost(1, "proj", 12e6, 12e6, 32, 32, 768, 32)

    def test_whole_frames_with_forward_only_lengths(self):
        gru = replace(self.conv, name="gru", activation_bytes=16392, gradient_bytes=16384)
        layers = [self.conv, gru, self.proj]
        packed = packed_stages(layers, 32, 121, 8)
        for layer, old, width in zip(packed[:2], layers[:2], (1024, 2048), strict=True):
            self.assertEqual(layer, replace(old, gradient_bytes=121 * width / 32,
                                            activation_bytes=121 * width / 32 + 8))
        self.assertEqual(packed[-1], self.proj)
        self.assertEqual(packed_stages(layers, 32, 256, 8), layers)
        for frames in (31, 257, 121.5):
            with self.assertRaises(ValueError):
                packed_stages(layers, 32, frames, 8)
        with self.assertRaises(ValueError):
            packed_stages([replace(self.conv, activation_bytes=8192)], 32, 121, 8)

    def test_legal_plan_counts_codec_and_both_wire_directions(self):
        # The per-sample byte estimate is fractional at batch size 7.
        # Its wire total must still contain exactly 29 full time steps.
        stages = packed_stages([self.conv, self.proj], 7, 29, 8)
        args = self.ids, dict.fromkeys(self.ids, stages), dict.fromkeys(self.ids, 7), self.world, 1
        local, plan = propose(*args, dict.fromkeys(self.ids, {"conv": 1200}))
        self.assertAlmostEqual(local, neural_trace("ours_no_d2d", *args, 0.)["round_s"])
        self.assertEqual((plan.owner, plan.helper, plan.cut), ("a", "b", 0))
        self.assertTrue(plan.execution_plan().pack_valid)
        self.assertEqual(plan.wire_bytes, 2 * (29 * 1024 + 768 + 32 + 128) + 7 * 8)
        self.assertAlmostEqual(plan.codec_s, 1200 / 3e8 + 1200 / 2e9)
        self.assertAlmostEqual(plan.saving_s, local - plan.elapsed_s)
        self.assertGreater(plan.saving_s, 0)

    def test_neighbor_and_benefit_required(self):
        layers = packed_stages([self.conv, self.proj], 32, 121, 8)
        args = self.ids, dict.fromkeys(self.ids, layers), dict.fromkeys(self.ids, 32)
        free = dict.fromkeys(self.ids, {"conv": 0})
        slow = dict.fromkeys(self.ids, {"conv": 1e12})
        local, candidate = propose(*args, self.world, 1, free)
        self.assertIsNotNone(candidate)
        self.assertEqual(propose(*args, replace(self.world, d2d_edges=()), 1, free), (local, None))
        self.assertEqual(propose(*args, self.world, 1, slow), (local, None))
        self.assertEqual(propose(*args, self.world, 1, free, traffic_weight=1e5), (local, None))
        with self.assertRaises(ValueError):
            propose(*args, self.world, 1, free, traffic_weight=float("nan"))

    def test_control_cost_charges_both_barriers(self):
        def cost(up):
            flows = [LinkFlow(c, c if up else "server", "server" if up else c, 0., 8 if up else 32)
                     for c in self.ids]
            return max(simulate_client_server_flows(self.world, flows, 1,
                                                    "uplink" if up else "downlink").values())
        self.assertAlmostEqual(control_cost(self.world, self.ids, 1), cost(True) + cost(False), places=12)
