"""Unit and integration tests for CooperativeRouting."""

import pytest

from wsn.config import EnergyConfig, RoutingConfig, SimConfig
from wsn.routing.cooperative import CooperativeRouting
from wsn.simulator import Simulator
from wsn.types import LinkEstimate, NeighborInfo, Packet, PacketType


def test_hysteresis_and_hold_time_prevent_flapping():
    cfg = RoutingConfig(hysteresis_margin=0.15, min_hold_time_s=10.0)
    ecfg = EnergyConfig()
    rt = CooperativeRouting(cfg, ecfg, sink_id=0)

    pkt = Packet(1, PacketType.DATA, 1, -1, 1, 0, 1, 1024, 0.0, path_history=[1])
    neighbors = {
        2: NeighborInfo(2, gradient=1.0, residual_energy_ratio=0.8, queue_load_ratio=0.0, last_seen_s=0.0),
        3: NeighborInfo(3, gradient=1.0, residual_energy_ratio=0.75, queue_load_ratio=0.0, last_seen_s=0.0),
    }
    estimates = {
        2: LinkEstimate(2, -70.0, 20.0, 0.9, 0.9, 1.2, 0.9, 0.0, 10),
        3: LinkEstimate(3, -72.0, 18.0, 0.85, 0.85, 1.3, 0.9, 0.0, 10),
    }

    d1 = rt.select_next_hop(1, 2.0, pkt, neighbors, estimates, t=0.0)
    assert d1.next_hop_id == 2

    # Slightly better node 3, but within hold time and below hysteresis margin -> keep node 2
    neighbors[3].residual_energy_ratio = 0.95
    estimates[3].prr_forward = 0.95
    d2 = rt.select_next_hop(1, 2.0, pkt, neighbors, estimates, t=2.0)
    assert d2.next_hop_id == 2
    assert rt.route_changes == 0


def test_priority_backoff_orders_higher_score_earlier():
    cfg = RoutingConfig(relay_backoff_max_s=0.01, relay_jitter_max_s=0.0)
    ecfg = EnergyConfig()
    rt = CooperativeRouting(cfg, ecfg, sink_id=0)

    pkt = Packet(1, PacketType.DATA, 1, 4, 1, 0, 1, 1024, 0.0, path_history=[1])
    neighbors_hi = {
        1: NeighborInfo(1, gradient=3.0, residual_energy_ratio=1.0, queue_load_ratio=0.0, last_seen_s=0.0),
        0: NeighborInfo(0, gradient=0.0, residual_energy_ratio=1.0, queue_load_ratio=0.0, last_seen_s=0.0),
    }
    est_hi = {
        1: LinkEstimate(1, -65.0, 25.0, 0.95, 0.95, 1.1, 0.95, 0.0, 10),
        0: LinkEstimate(0, -65.0, 25.0, 0.95, 0.95, 1.1, 0.95, 0.0, 10),
    }

    b_high = rt.on_overhear(2, 1.0, 0.95, 0.0, pkt, neighbors_hi, est_hi, t=1.0)
    b_low = rt.on_overhear(3, 2.0, 0.20, 0.8, pkt, neighbors_hi, est_hi, t=1.0)
    assert b_high is not None and b_low is not None
    assert b_high < b_low


def test_cooperative_routing_end_to_end():
    cfg = SimConfig(seed=33, num_nodes=15, area_width_m=100.0, area_height_m=100.0, sink_pos=(50.0, 50.0), sim_duration_s=25.0)
    cfg.routing.strategy = "cooperative"
    sim = Simulator(cfg)
    m = sim.run()
    assert m.packets_generated > 0
    assert m.packets_delivered > 0
