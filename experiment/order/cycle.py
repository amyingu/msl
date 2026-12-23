"""Choose a partition for one rotation, without observing future channel draws."""
from __future__ import annotations

from dataclasses import replace
from itertools import product
import json
import math
import time
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp

from experiment.submission.sensitivity import choose, costs
from experiment.submission.timing import flow

CONFIG = dict(policy="cycle", period=10, nominal_fading_power=1.0, version=1)


def minimum_cover(queues, scores):
    """Minimum-cost partition into tuples containing one member per group."""
    if len(queues) not in (2, 3, 4):
        raise ValueError("expect two to four groups")
    n = len(queues[0])
    clients = [c for q in queues for c in q]
    if not n or any(len(q) != n for q in queues) or len(set(clients)) != len(clients):
        raise ValueError("expect two to four disjoint, equally sized queues")
    tuples = list(product(*queues))
    cost = np.array([scores[key] for key in tuples], dtype=float)
    if not np.isfinite(cost).all() or (cost < 0).any():
        raise ValueError("invalid tuple costs")
    if len(queues) == 2:
        rows, cols = linear_sum_assignment(cost.reshape(n, n))
        chosen = [tuples[i*n+j] for i, j in zip(rows, cols, strict=True)]
    else:
        # One binary variable per tuple. Exactly one chosen incident tuple per client.
        incidence = np.zeros((len(clients), len(tuples)))
        positions = {c: i for i, c in enumerate(clients)}
        for j, key in enumerate(tuples):
            for c in key:
                incidence[positions[c], j] = 1.
        with warnings.catch_warnings():
            # SciPy forwards the HiGHS thread limit to the native solver.
            warnings.filterwarnings("ignore", message=r"Unrecognized options detected: .*threads.*",
                                    category=RuntimeWarning)
            result = milp(cost, integrality=1, bounds=Bounds(0., 1.),
                          constraints=LinearConstraint(incidence, 1., 1.),
                          options={"mip_rel_gap": 0., "threads": 1})
        if not result.success:
            raise RuntimeError(f"cycle assignment failed: {result.message}")
        chosen = [tuples[i] for i in np.flatnonzero(result.x > .5)]
        if not math.isclose(sum(scores[k] for k in chosen), result.fun, rel_tol=1e-7, abs_tol=1e-7):
            raise RuntimeError("assignment objective mismatch")
    if len(chosen) != n or {c for k in chosen for c in k} != set(clients):
        raise RuntimeError("assignment does not cover every client once")
    return sorted(chosen, key=lambda k: (scores[k], k))


def build(groups, stages, batches, world, batch_size):
    """Use unit fading power as a static predictor. No sampled fade is accessed."""
    queues = [sorted(c for c in groups if groups[c] == g) for g in sorted(set(groups.values()))]
    if len(queues) not in (2, 3, 4) or any(len(q) != CONFIG["period"] for q in queues):
        raise ValueError("unsupported rotation dimensions")
    nominal = {1: dict.fromkeys(groups, CONFIG["nominal_fading_power"])}
    forecast = replace(world, uplink_fading_power=nominal, downlink_fading_power=nominal)
    scores = {}
    for key in product(*queues):
        ids = list(key)
        offload = choose("msl", ids, stages, batches, forecast, 1)
        elapsed, _ = costs(ids, offload, stages, batches, forecast, 1)
        coord = max(flow(forecast, 1, dict.fromkeys(ids, 8*batch_size), "downlink").values())
        scores[key] = elapsed + coord
    return minimum_cover(queues, scores), scores


def decisions(groups, stages, world, batch_size, rounds):
    """Charge all planning to the first round. Recompute offloads at execution."""
    start = time.process_time_ns()
    batches = dict.fromkeys(groups, batch_size)
    order, scores = build(groups, stages, batches, world, batch_size)
    setup_ns = time.process_time_ns() - start
    for i in range(1, rounds+1):
        start = time.process_time_ns()
        key = order[(i-1) % len(order)]
        ids = list(key)
        setup = setup_ns if i == 1 else 0
        select_ns = time.process_time_ns() - start + setup
        start = time.process_time_ns()
        offload = choose("msl", ids, stages, batches, world, i)
        search_ns = time.process_time_ns() - start
        net, payload = costs(ids, offload, stages, batches, world, i)
        coord = max(flow(world, i, dict.fromkeys(ids, 8*batch_size), "downlink").values())
        yield dict(round=i, selected=" ".join(ids), candidates=len(scores) if i == 1 else 1,
                   score_s=scores[key], pairs=len(offload), plan=json.dumps(offload), d2d_bytes=payload,
                   setup_s=setup/1e9, select_s=select_ns/1e9, search_s=search_ns/1e9,
                   coordinate_s=coord, device_network_s=net)
