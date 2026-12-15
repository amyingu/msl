"""Fixed-pair sensitivity to equal-release backward scheduling in the frozen clock."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiment.iemocap_system_timing import (BATCH, DEFAULT_ROOT, ROOT, ROUNDS, SEEDS, SESSIONS,
                                              cost_inputs, panel)
from experiment.submission.common import read_csv, write_csv
from msl.d2d.clock import compute_seconds, optimizer_seconds, suffix_gradient_return_bytes
from msl.d2d.physics import load_config
from msl.d2d.wireless import (LinkFlow, assign_physical_world, simulate_client_server_flows,
                              simulate_d2d_flows)


def check_pair(row, world, stages):
    # Three active devices allow at most one pair. Both cut gradients sent
    # to that helper have the same size, release time and downlink rate.
    selected = row["selected"].split()
    (owner, helper, cut), = json.loads(row["plans"])
    third, = set(selected) - {owner, helper}
    down = simulate_client_server_flows(world, [
        LinkFlow(c, "server", helper if c == owner else c, 0., BATCH * stages[c][-1].gradient_bytes)
        for c in selected], int(row["round"]), "downlink")
    if down[owner] != down[helper]:
        raise ValueError("equal release check requires simultaneous gradient arrival")
    freq = world.frequency_hz

    def work(layers, device):
        return compute_seconds(sum(x.backward_cycles for x in layers), BATCH, freq[device])

    first = down[owner]
    other = down[third] + work(stages[third], third) + optimizer_seconds(stages[third], BATCH, freq[third])
    own = work(stages[helper], helper) + optimizer_seconds(stages[helper], BATCH, freq[helper])
    suffix = work(stages[owner][cut + 1:], helper)
    prefix = work(stages[owner][:cut + 1], owner)
    payload, _, _ = suffix_gradient_return_bytes(stages[owner], cut, BATCH)

    def barrier(release, finished):
        received = simulate_d2d_flows(world, [LinkFlow("return", helper, owner, release, payload)])["return"]
        return max(other, finished, received + prefix + optimizer_seconds(stages[owner], BATCH, freq[owner]))

    # These totals coincide in real arithmetic, yet their evaluation orders differ.
    delta = (first + suffix + own) - (first + own + suffix)
    owner_first = barrier(first + suffix, first + suffix + own)
    legacy = barrier(first + own + suffix, first + own) if delta > 0 else owner_first
    if abs(delta) > 1e-12 or abs(legacy - float(row["backward_s"])) > 1e-9:
        raise ValueError("fixed-pair replay differs from frozen accounting")
    return delta > 0, legacy - owner_first


def run(root):
    cpu, _, costs, hashes = cost_inputs(root)
    names = panel(root, SESSIONS[0], "outer", cpu)[0]
    stages = {cid: costs[m] for cid, m in names.items()}
    rows = read_csv(DEFAULT_ROOT / "d2d/rounds.csv")
    summary = []
    for seed in SEEDS:
        world = assign_physical_world(sorted(names), seed, load_config(), dataset="iemocap")
        selected = [r for r in rows if int(r["seed"]) == seed and r["policy"] == "msl_robust"]
        if world.digest() != hashes[str(seed)] or [int(r["round"]) for r in selected] != list(range(1, ROUNDS + 1)):
            raise ValueError("unexpected devices or schedule")
        results = [check_pair(r, world, stages) for r in selected if int(r["pair_count"])]
        summary.append(dict(seed=seed, rounds=ROUNDS, paired=len(results), reordered=sum(a for a, _ in results),
                            original_s=sum(float(r["device_network_s"]) for r in selected),
                            saving_s=sum(b for _, b in results), max_round_saving_s=max(b for _, b in results)))
    write_csv(root / "tables/order_check.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    run(parser.parse_args().root)
