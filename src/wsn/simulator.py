"""SimPy discrete-event WSN simulator."""

from __future__ import annotations

import math
from typing import Any, Callable, Optional
import networkx as nx
import numpy as np
import simpy

from wsn.channel import ChannelModel, InterferenceBurst
from wsn.config import SimConfig
from wsn.mac import WirelessMedium
from wsn.metrics import SimMetrics, compute_metrics
from wsn.mobility import MobilityModel
from wsn.node import SensorNode
from wsn.optimization.bandit import LinUCBBandit
from wsn.optimization.rule_based import RuleBasedOptimizer
from wsn.routing.base import RoutingStrategy
from wsn.routing.baselines import DirectRouting, ETXRouting, MinHopRouting, RandomRelayRouting
from wsn.types import Packet


class Simulator:
    """Orchestrates WSN deployment, traffic, mobility, faults, interference, and metrics."""

    def __init__(
        self,
        cfg: SimConfig,
        routing_factory: Optional[Callable[[int, np.random.Generator], RoutingStrategy]] = None,
    ) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.env = simpy.Environment()
        self.channel = ChannelModel(cfg.channel, self.rng)
        self.positions: dict[int, tuple[float, float]] = {}
        self.nodes: dict[int, SensorNode] = {}
        self._pkt_id_counter = 0

        # Add configured interference bursts
        for b in cfg.interference_bursts:
            self.channel.add_interference_burst(
                InterferenceBurst(
                    start_s=float(b["start_s"]),
                    end_s=float(b["end_s"]),
                    x=float(b["x"]),
                    y=float(b["y"]),
                    radius_m=float(b["radius_m"]),
                    power_dbm=float(b["power_dbm"]),
                )
            )

        # Deploy sink (id=0) and sensor nodes (1..num_nodes)
        self.positions[0] = (float(cfg.sink_pos[0]), float(cfg.sink_pos[1]))
        for nid in range(1, cfg.num_nodes + 1):
            x = float(self.rng.uniform(0.0, cfg.area_width_m))
            y = float(self.rng.uniform(0.0, cfg.area_height_m))
            self.positions[nid] = (x, y)

        self.medium = WirelessMedium(
            env=self.env,
            channel=self.channel,
            positions=self.positions,
            bitrate_bps=cfg.bitrate_bps,
            cca_threshold_dbm=cfg.mac.cca_threshold_dbm,
        )
        self.mobility = MobilityModel(
            width_m=cfg.area_width_m,
            height_m=cfg.area_height_m,
            speed_mps=cfg.mobility_speed_mps,
            rng=self.rng,
        )

        self._routing_factory = routing_factory or self._default_routing_factory

        self.rule_optimizer: Optional[RuleBasedOptimizer] = None
        if cfg.optimization.mode == "rule_based":
            self.rule_optimizer = RuleBasedOptimizer(cfg.optimization, cfg.routing)
        self.bandit_optimizer: Optional[LinUCBBandit] = None
        if cfg.optimization.mode == "bandit":
            self.bandit_optimizer = LinUCBBandit(cfg.optimization)

        # Create nodes
        for nid in range(0, cfg.num_nodes + 1):
            is_sink = (nid == 0)
            init_e = cfg.energy.initial_energy_j
            if not is_sink and cfg.heterogeneous_energy:
                init_e = float(self.rng.uniform(0.4 * init_e, 1.6 * init_e))

            node_rng = np.random.default_rng(int(self.rng.integers(0, 2**31 - 1)))
            routing = self._routing_factory(nid, node_rng)
            node = SensorNode(
                node_id=nid,
                is_sink=is_sink,
                env=self.env,
                cfg=cfg,
                medium=self.medium,
                routing=routing,
                rng=node_rng,
                sim=self,
                initial_energy_j=init_e,
            )
            self.nodes[nid] = node
            self.medium.register_node(node)

        # Metrics state
        self.packets_generated = 0
        self.delivered_delays_s: list[float] = []
        self.delivered_records: list[dict[str, Any]] = []
        self.time_to_first_death_s: Optional[float] = None
        self.time_to_partition_s: Optional[float] = None
        self._delivered_keys: set[tuple[int, int]] = set()
        self._recent_outcomes: list[tuple[float, bool]] = []

    def _default_routing_factory(self, node_id: int, node_rng: np.random.Generator) -> RoutingStrategy:
        strat = self.cfg.routing.strategy
        if strat == "direct":
            return DirectRouting(sink_id=0)
        if strat == "min_hop":
            return MinHopRouting(sink_id=0)
        if strat == "etx":
            return ETXRouting(sink_id=0)
        if strat == "random_relay":
            return RandomRelayRouting(rng=node_rng, sink_id=0)
        from wsn.routing.cooperative import CooperativeRouting
        return CooperativeRouting(
            cfg=self.cfg.routing,
            energy_cfg=self.cfg.energy,
            sink_id=0,
            rng=node_rng,
            bandit=self.bandit_optimizer if self.cfg.optimization.mode == "bandit" else None,
        )

    def alloc_pkt_id(self) -> int:
        self._pkt_id_counter += 1
        return self._pkt_id_counter

    def record_packet_generated(self, pkt: Packet) -> None:
        self.packets_generated += 1

    def record_packet_delivered(self, pkt: Packet, delivered_at_s: float, path: list[int]) -> None:
        key = (pkt.origin_id, pkt.seq_num)
        if key in self._delivered_keys:
            return
        self._delivered_keys.add(key)
        delay = max(0.0, delivered_at_s - pkt.created_at_s)
        self.delivered_delays_s.append(delay)
        self.delivered_records.append(
            {
                "origin": pkt.origin_id,
                "seq": pkt.seq_num,
                "delay_s": delay,
                "delivered_at_s": delivered_at_s,
                "path": path,
                "relayed": pkt.is_relay_tx,
            }
        )
        self._recent_outcomes.append((delivered_at_s, True))

    def on_hop_outcome(self, src_id: int, dst_id: int, ok: bool, pkt: Packet, t: float) -> None:
        if not ok:
            self._recent_outcomes.append((t, False))
        if self.bandit_optimizer is not None:
            node = self.nodes.get(src_id)
            if node is not None and hasattr(node.routing, "_pending_bandit_ctx"):
                ctx = node.routing._pending_bandit_ctx.pop((pkt.origin_id, pkt.seq_num), None)
                if ctx is not None:
                    delay_norm = min(1.0, max(0.0, t - pkt.created_at_s) / 1.0)
                    self.bandit_optimizer.update(ctx, delivered=ok, energy_norm=0.2, delay_norm=delay_norm)

    def on_node_died(self, node_id: int, t: float) -> None:
        if self.time_to_first_death_s is None:
            self.time_to_first_death_s = t

    def _nominal_comm_range_m(self) -> float:
        # Distance where mean RX power >= -88 dBm
        budget = self.cfg.channel.tx_power_dbm - (-88.0) - self.cfg.channel.pl_d0_db
        return self.cfg.channel.d0_m * (10.0 ** (budget / (10.0 * self.cfg.channel.path_loss_exponent)))

    def is_network_partitioned(self) -> bool:
        r_max_sq = self._nominal_comm_range_m() ** 2
        alive_ids = [nid for nid, n in self.nodes.items() if n.is_alive]
        if 0 not in alive_ids:
            return True
        if len(alive_ids) <= 1:
            return False
        # Fast BFS from sink 0
        visited = {0}
        queue = [0]
        pos = self.positions
        while queue:
            u = queue.pop()
            ux, uy = pos[u]
            for v in alive_ids:
                if v not in visited:
                    vx, vy = pos[v]
                    if (ux - vx) ** 2 + (uy - vy) ** 2 <= r_max_sq:
                        visited.add(v)
                        queue.append(v)
        return len(visited) < len(alive_ids)

    def _traffic_loop(self, node: SensorNode, interval_s: float):
        # Warm-up 3.0 s for initial neighbor discovery
        yield self.env.timeout(3.0 + float(self.rng.uniform(0.0, interval_s)))
        while node.is_alive:
            node.generate_data_packet()
            yield self.env.timeout(interval_s)

    def _mobility_and_monitor_loop(self):
        dt = 2.0
        prev_alive = -1
        while True:
            yield self.env.timeout(dt)
            self.mobility.step(self.positions, dt, sink_id=0)
            if self.time_to_partition_s is None:
                cur_alive = sum(1 for n in self.nodes.values() if n.is_alive)
                if self.cfg.mobility_speed_mps > 0.0 or cur_alive != prev_alive:
                    prev_alive = cur_alive
                    if self.is_network_partitioned():
                        self.time_to_partition_s = self.env.now

    def _failure_injector(self):
        if self.cfg.failure_time_s is None or self.cfg.failure_count <= 0:
            return
        yield self.env.timeout(self.cfg.failure_time_s)
        alive = [nid for nid, n in self.nodes.items() if nid != 0 and n.is_alive]
        count = min(self.cfg.failure_count, len(alive))
        if count > 0:
            victims = self.rng.choice(alive, size=count, replace=False)
            for vid in victims:
                self.nodes[int(vid)].kill()

    def _optimization_loop(self):
        if self.rule_optimizer is None:
            return
        w_s = self.cfg.optimization.window_s
        while True:
            yield self.env.timeout(w_s)
            now = self.env.now
            recent = [ok for ts, ok in self._recent_outcomes if ts >= now - w_s]
            recent_pdr = (sum(1 for x in recent if x) / len(recent)) if recent else 1.0
            sensors = [n for nid, n in self.nodes.items() if nid != 0 and n.is_alive]
            if sensors:
                arr = np.array([n.energy.residual_j for n in sensors], dtype=float)
                mean_e = float(np.mean(arr))
                energy_cv = float(np.std(arr) / mean_e) if mean_e > 1e-12 else 0.0
            else:
                energy_cv = 0.0
            self.rule_optimizer.step(now, recent_pdr, energy_cv)

    def start(self) -> None:
        for node in self.nodes.values():
            node.start_processes()
            if not node.is_sink:
                interval = self.cfg.traffic_interval_s
                if self.cfg.uneven_traffic and node.node_id % 4 == 1:
                    interval = max(0.4, interval * 0.35)
                self.env.process(self._traffic_loop(node, interval))
        self.env.process(self._mobility_and_monitor_loop())
        self.env.process(self._failure_injector())
        self.env.process(self._optimization_loop())

    def run(self, until_s: Optional[float] = None) -> SimMetrics:
        self.start()
        target = self.cfg.sim_duration_s if until_s is None else until_s
        self.env.run(until=target)
        return self.collect_metrics(target)

    def collect_metrics(self, duration_s: Optional[float] = None) -> SimMetrics:
        dur = self.cfg.sim_duration_s if duration_s is None else duration_s
        sensors = [n for nid, n in self.nodes.items() if nid != 0]
        return compute_metrics(
            packets_generated=self.packets_generated,
            delivered_delays_s=self.delivered_delays_s,
            initial_energies_j=[n.energy.initial_j for n in sensors],
            residual_energies_j=[n.energy.residual_j for n in sensors],
            time_to_first_death_s=self.time_to_first_death_s,
            time_to_partition_s=self.time_to_partition_s,
            control_packets_tx=sum(n.ctrl_pkts_tx for n in self.nodes.values()),
            data_packets_tx=sum(n.data_pkts_tx for n in self.nodes.values()),
            control_bits_tx=sum(n.ctrl_bits_tx for n in self.nodes.values()),
            data_bits_tx=sum(n.data_bits_tx for n in self.nodes.values()),
            total_route_changes=sum(n.routing.record_route_change_count() for n in sensors),
            sim_duration_s=dur,
            alive_nodes_end=sum(1 for n in sensors if n.is_alive),
        )
