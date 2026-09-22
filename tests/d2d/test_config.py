import json

import pytest

from msl.d2d.config import load_config, validate_config
from msl.d2d.frozen_world import assign_stratified_world


def test_formal_config_uses_cited_ranges():
    config = load_config()
    assert config["f_hz"] == {
        "low": 3.0e8,
        "high": 2.0e9,
        "citation": "Cui TCAD 2022 [0.3, 2.0] GHz",
    }
    assert config["r_cs_bps"] == {
        "low": 1.0e7,
        "high": 2.0e7,
        "citation": "Shi DATE 2025 Wi-Fi [10, 20] Mbps",
    }
    assert config["r_d2d_bps"] == {
        "low": 2.0e7,
        "high": 4.0e7,
        "citation": "Shi DATE 2025 5G [20, 40] Mbps",
    }


@pytest.mark.parametrize("key", ("f_hz", "r_cs_bps", "r_d2d_bps"))
def test_invalid_range_is_rejected(key):
    config = json.loads(json.dumps(load_config()))
    config[key] = {"low": 2.0, "high": 1.0}
    with pytest.raises(ValueError, match=key):
        validate_config(config)


def test_stratified_world_spans_each_cluster_and_symmetric_d2d():
    clients = [f"c{index}" for index in range(6)]
    groups = {client_id: index // 3 for index, client_id in enumerate(clients)}
    args = (clients, groups, 101, 0.3, 2.0, 10.0, 20.0, 20.0, 40.0)
    freq, r_cs, r_d2d = assign_stratified_world(*args, dataset="toy")
    assert (freq, r_cs, r_d2d) == assign_stratified_world(*args, dataset="toy")
    for group_id in (0, 1):
        members = [client_id for client_id in clients if groups[client_id] == group_id]
        assert {freq[client_id] for client_id in members} == {0.3, 1.15, 2.0}
        assert {r_cs[client_id] for client_id in members} == {10.0, 15.0, 20.0}
    assert min(r_d2d.values()) == 20.0
    assert max(r_d2d.values()) == 40.0
    for (left, right), rate in r_d2d.items():
        assert r_d2d[(right, left)] == rate
