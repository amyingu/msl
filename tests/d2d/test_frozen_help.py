from msl.d2d.forward_clock import local_forward_bar_rates, scheduled_finish_help
from msl.d2d.frozen_world import assign_frozen_world
from msl.d2d.world import LayerCost


def _layers():
    return [
        LayerCost(0, "a", 1.0e6, 1000.0),
        LayerCost(1, "b", 9.0e6, 2000.0),
        LayerCost(2, "c", 1.0e5, 512.0),
    ]


def test_frozen_assignment_unique_and_fixed():
    ids = [f"c{i:03d}" for i in range(10)]
    freq, r_cs, r_d2d = assign_frozen_world(ids, 3e8, 2e9, 1e7, 2e7, 2e7, 4e7)
    assert len(set(freq.values())) == 10
    assert min(freq.values()) == 3e8
    assert max(freq.values()) == 2e9
    assert min(r_cs.values()) == 1e7
    assert max(r_cs.values()) == 2e7
    assert min(r_d2d.values()) >= 2e7
    assert max(r_d2d.values()) <= 4e7


def test_scheduled_helper_must_finish_own_work_first():
    layers = {"slow": _layers(), "fast": _layers()}
    freq = {"slow": 3e8, "fast": 2e9}
    r_cs = {"slow": 1e7, "fast": 2e7}
    r_d2d = {("slow", "fast"): 3e7, ("fast", "slow"): 3e7}
    local = local_forward_bar_rates("slow", _layers(), 64, 3e8, 1e7)
    t, bars, plans = scheduled_finish_help(
        ["slow", "fast"], layers, freq, r_cs, r_d2d, {"slow": 64, "fast": 64}
    )
    assert plans
    assert plans[0][1] == "fast"
    assert t < local.t_arrival
    assert bars["fast"].helper_id is None
