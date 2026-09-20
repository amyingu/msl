from msl.d2d.forward_clock import greedy_forward_d2d, local_forward_bar
from msl.d2d.latency import LinkRates
from msl.d2d.world import LayerCost


def _layers():
    return [
        LayerCost(0, "a", 1.0e6, 1000.0),
        LayerCost(1, "b", 9.0e6, 2000.0),
        LayerCost(2, "c", 1.0e5, 512.0),
    ]


def test_forward_sync_is_max_of_comp_plus_upload():
    link = LinkRates(1.0e9, 1.0e9, 1.0e9, 0.0, 1.0, "test")
    slow = local_forward_bar("slow", _layers(), 64, 4.0e8, link)
    fast = local_forward_bar("fast", _layers(), 64, 2.0e9, link)
    assert slow.t_arrival > fast.t_arrival
    assert abs(slow.t_arrival - (slow.t_cm + slow.t_tm)) < 1e-12


def test_forward_d2d_requires_unscheduled_faster_helper():
    link = LinkRates(1.0e9, 1.0e9, 1.0e9, 0.0, 1.0, "test")
    layers = {"slow": _layers(), "fast": _layers()}
    local = local_forward_bar("slow", _layers(), 64, 4.0e8, link)
    t, _bars, plans = greedy_forward_d2d(
        ["slow"],
        ["slow", "fast"],
        {"slow": 0, "fast": 0},
        layers,
        {"slow": 4.0e8, "fast": 2.0e9},
        {"slow": 64},
        link,
        1,
    )
    assert plans and t < local.t_arrival
    t2, _bars2, plans2 = greedy_forward_d2d(
        ["slow", "fast"],
        ["slow", "fast"],
        {"slow": 0, "fast": 0},
        layers,
        {"slow": 4.0e8, "fast": 2.0e9},
        {"slow": 64, "fast": 64},
        link,
        1,
    )
    assert plans2 == []
    assert abs(t2 - local.t_arrival) < 1e-9
