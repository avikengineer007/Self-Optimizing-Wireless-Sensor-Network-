"""Unit tests for MACLayer queue bounds and Simulator-backed CSMA/CA delivery."""

import numpy as np
import pytest

from wsn.config import SimConfig
from wsn.simulator import Simulator


def test_mac_delivers_packets_in_small_network():
    cfg = SimConfig(seed=10, num_nodes=6, area_width_m=40.0, area_height_m=40.0, sink_pos=(20.0, 20.0), sim_duration_s=20.0)
    cfg.routing.strategy = "direct"
    sim = Simulator(cfg)
    m = sim.run()
    assert m.packets_generated > 0
    assert m.packets_delivered > 0
    assert 0.0 < m.pdr <= 1.0


def test_mac_queue_limit_enforced():
    cfg = SimConfig(seed=11, num_nodes=2, area_width_m=20.0, area_height_m=20.0, sink_pos=(10.0, 10.0), sim_duration_s=10.0)
    cfg.mac.max_queue_size = 3
    cfg.routing.strategy = "direct"
    sim = Simulator(cfg)
    node = sim.nodes[1]
    from wsn.types import Packet, PacketType

    for i in range(6):
        pkt = Packet(
            pkt_id=sim.alloc_pkt_id(),
            pkt_type=PacketType.DATA,
            src_id=1,
            dst_id=0,
            origin_id=1,
            final_dst_id=0,
            seq_num=i + 1,
            bits=512,
            created_at_s=0.0,
        )
        node.mac.enqueue(pkt)
    assert len(node.mac.queue) == 3
    assert node.mac.dropped_queue_full == 3
