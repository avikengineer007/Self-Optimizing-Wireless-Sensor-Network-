"""Unit and integration tests for baseline routing strategies."""

import pytest

from wsn.config import SimConfig
from wsn.simulator import Simulator


@pytest.mark.parametrize("strategy", ["direct", "min_hop", "etx", "random_relay"])
def test_baseline_strategies_run_end_to_end(strategy: str):
    cfg = SimConfig(
        seed=21,
        num_nodes=12,
        area_width_m=80.0,
        area_height_m=80.0,
        sink_pos=(40.0, 40.0),
        sim_duration_s=25.0,
        traffic_interval_s=2.0,
    )
    cfg.routing.strategy = strategy
    sim = Simulator(cfg)
    m = sim.run()
    assert m.packets_generated > 0
    assert m.packets_delivered > 0
    assert m.total_energy_consumed_j > 0.0
