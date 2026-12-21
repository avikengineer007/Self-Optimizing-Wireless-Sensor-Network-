"""SensorNode actor wiring EnergyModel, LinkEstimator, NeighborTable, MACLayer, and Routing."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional
import numpy as np
import simpy

from wsn.config import SimConfig
from wsn.energy import EnergyModel
from wsn.link_estimator import LinkEstimator
from wsn.mac import MACLayer, WirelessMedium
from wsn.neighbor import NeighborTable
from wsn.routing.base import RoutingStrategy
from wsn.types import Packet, PacketType, ReceptionResult

if TYPE_CHECKING:
    from wsn.simulator import Simulator


class SensorNode:
    """Discrete-event SimPy sensor node (or sink when node_id == 0)."""

    def __init__(
        self,
        node_id: int,
        is_sink: bool,
        env: simpy.Environment,
        cfg: SimConfig,
        medium: WirelessMedium,
        routing: RoutingStrategy,
        rng: np.random.Generator,
        sim: Simulator,
        initial_energy_j: Optional[float] = None,
    ) -> None:
        self.node_id = node_id
        self.is_sink = is_sink
        self.env = env
        self.cfg = cfg
        self.medium = medium
        self.routing = routing
        self.rng = rng
        self.sim = sim

        init_e = 1e9 if is_sink else initial_energy_j
        self.energy = EnergyModel(cfg.energy, initial_energy_j=init_e)
        self.estimator = LinkEstimator(cfg.link_estimator)
        self.neighbor_table = NeighborTable(node_id, is_sink, cfg.neighbor)
        self.mac = MACLayer(
            env=env,
            node=self,
            medium=medium,
            cfg=cfg.mac,
            rng=rng,
            tx_power_dbm=cfg.channel.tx_power_dbm,
            ack_bits=cfg.ack_packet_bits,
        )

        self._seq_counter = 0
        self._beacon_seq = 0
        self._seen_data: set[tuple[int, int]] = set()
        self._pending_relays: dict[tuple[int, int], simpy.events.Process] = {}
        self._canceled_relays: set[tuple[int, int]] = set()
        self._killed_externally = False
        self._death_recorded = False

        # Counters
        self.ctrl_pkts_tx = 0
        self.data_pkts_tx = 0
        self.ctrl_bits_tx = 0
        self.data_bits_tx = 0

        # Active relay path tracking for dashboard/metrics
        self.last_next_hop: Optional[int] = None
        self.last_used_relay: bool = False

    @property
    def is_alive(self) -> bool:
        return (not self._killed_externally) and self.energy.is_alive

    def kill(self) -> None:
        self._killed_externally = True
        self.energy.residual_j = 0.0
        self._check_death()

    def _check_death(self) -> None:
        if not self.is_sink and not self.is_alive and not self._death_recorded:
            self._death_recorded = True
            self.sim.on_node_died(self.node_id, self.env.now)

    def alloc_pkt_id(self) -> int:
        return self.sim.alloc_pkt_id()

    def start_processes(self) -> None:
        self.env.process(self.mac.run())
        self.env.process(self._beacon_loop())
        if not self.is_sink:
            self.env.process(self._idle_energy_loop())

    def _idle_energy_loop(self):
        while self.is_alive:
            yield self.env.timeout(1.0)
            if self.is_alive:
                self.energy.consume_idle(1.0)
                self._check_death()

    def _beacon_loop(self):
        # Stagger initial beacon to avoid synchronized collisions
        yield self.env.timeout(float(self.rng.uniform(0.05, 0.5)))
        while self.is_alive:
            self._beacon_seq += 1
            pkt = Packet(
                pkt_id=self.alloc_pkt_id(),
                pkt_type=PacketType.BEACON,
                src_id=self.node_id,
                dst_id=-1,
                origin_id=self.node_id,
                final_dst_id=0,
                seq_num=self._beacon_seq,
                bits=self.cfg.ctrl_packet_bits,
                created_at_s=self.env.now,
                beacon_gradient=self.neighbor_table.gradient,
                beacon_energy_ratio=self.energy.energy_ratio,
                beacon_queue_ratio=self.mac.queue_load_ratio,
            )
            self.mac.enqueue(pkt)
            self.neighbor_table.prune_stale(
                self.env.now, max_age_s=self.cfg.neighbor.trickle_i_max_s * 2.5, estimator=self.estimator
            )
            interval = self.neighbor_table.step_trickle(consistent=True)
            yield self.env.timeout(interval)

    def generate_data_packet(self) -> None:
        if not self.is_alive or self.is_sink:
            return
        self._seq_counter += 1
        pkt = Packet(
            pkt_id=self.alloc_pkt_id(),
            pkt_type=PacketType.DATA,
            src_id=self.node_id,
            dst_id=-1,
            origin_id=self.node_id,
            final_dst_id=0,
            seq_num=self._seq_counter,
            bits=self.cfg.data_packet_bits,
            created_at_s=self.env.now,
            hop_count=0,
            path_history=[self.node_id],
        )
        self._seen_data.add((pkt.origin_id, pkt.seq_num))
        self.sim.record_packet_generated(pkt)
        self._forward_packet(pkt)

    def _forward_packet(self, pkt: Packet) -> None:
        if not self.is_alive:
            return
        estimates = self.estimator.get_all_estimates(self.env.now)
        decision = self.routing.select_next_hop(
            node_id=self.node_id,
            local_gradient=self.neighbor_table.gradient,
            pkt=pkt,
            neighbors=self.neighbor_table.neighbors,
            estimates=estimates,
            t=self.env.now,
        )
        if decision.next_hop_id is None:
            return

        self.last_next_hop = decision.next_hop_id
        self.last_used_relay = decision.use_cooperation

        fwd = Packet(
            pkt_id=self.alloc_pkt_id(),
            pkt_type=PacketType.DATA,
            src_id=self.node_id,
            dst_id=decision.next_hop_id,
            origin_id=pkt.origin_id,
            final_dst_id=pkt.final_dst_id,
            seq_num=pkt.seq_num,
            bits=pkt.bits,
            created_at_s=pkt.created_at_s,
            hop_count=pkt.hop_count + 1,
            is_relay_tx=False,
            path_history=list(pkt.path_history),
        )

        def on_done(ok: bool) -> None:
            self.sim.on_hop_outcome(self.node_id, decision.next_hop_id, ok, pkt, self.env.now)

        self.mac.enqueue(fwd, on_complete=on_done)

    def on_tx_started(self, pkt: Packet, is_ctrl: bool) -> None:
        if is_ctrl:
            self.ctrl_pkts_tx += 1
            self.ctrl_bits_tx += pkt.bits
        else:
            self.data_pkts_tx += 1
            self.data_bits_tx += pkt.bits
        self._check_death()

    def on_receive(self, pkt: Packet, res: ReceptionResult, t: float) -> None:
        self._check_death()
        if not self.is_alive:
            return

        self.estimator.record_rx(pkt.src_id, res.rssi_dbm, res.snr_db, pkt.seq_num, t)

        if pkt.pkt_type == PacketType.BEACON:
            self.neighbor_table.update_from_beacon(
                neighbor_id=pkt.src_id,
                gradient=pkt.beacon_gradient,
                energy_ratio=pkt.beacon_energy_ratio,
                queue_ratio=pkt.beacon_queue_ratio,
                t=t,
                estimator=self.estimator,
            )
            return

        if pkt.pkt_type == PacketType.ACK:
            if pkt.ack_for_pkt_id is not None:
                self.mac.notify_ack(pkt.ack_for_pkt_id)
            if pkt.ack_for_origin is not None and pkt.ack_for_seq is not None:
                self._cancel_relay((pkt.ack_for_origin, pkt.ack_for_seq))
            return

        if pkt.pkt_type == PacketType.DATA:
            self.mac.send_ack(pkt.src_id, pkt)
            key = (pkt.origin_id, pkt.seq_num)
            if key in self._seen_data:
                return
            self._seen_data.add(key)

            new_path = list(pkt.path_history) + [self.node_id]
            if self.is_sink:
                self.sim.record_packet_delivered(pkt, t, new_path)
                return

            pkt_fwd = Packet(
                pkt_id=pkt.pkt_id,
                pkt_type=PacketType.DATA,
                src_id=pkt.src_id,
                dst_id=pkt.dst_id,
                origin_id=pkt.origin_id,
                final_dst_id=pkt.final_dst_id,
                seq_num=pkt.seq_num,
                bits=pkt.bits,
                created_at_s=pkt.created_at_s,
                hop_count=pkt.hop_count,
                is_relay_tx=pkt.is_relay_tx,
                relay_id=pkt.relay_id,
                path_history=new_path,
            )
            self._forward_packet(pkt_fwd)

    def on_overhear(self, pkt: Packet, res: ReceptionResult, t: float) -> None:
        self._check_death()
        if not self.is_alive:
            return

        self.estimator.record_rx(pkt.src_id, res.rssi_dbm, res.snr_db, pkt.seq_num, t)

        if pkt.pkt_type == PacketType.BEACON:
            self.neighbor_table.update_from_beacon(
                neighbor_id=pkt.src_id,
                gradient=pkt.beacon_gradient,
                energy_ratio=pkt.beacon_energy_ratio,
                queue_ratio=pkt.beacon_queue_ratio,
                t=t,
                estimator=self.estimator,
            )
            return

        if pkt.pkt_type == PacketType.ACK:
            if pkt.ack_for_origin is not None and pkt.ack_for_seq is not None:
                self._cancel_relay((pkt.ack_for_origin, pkt.ack_for_seq))
            return

        if pkt.pkt_type == PacketType.DATA:
            key = (pkt.origin_id, pkt.seq_num)
            if pkt.is_relay_tx:
                # Another relay already forwarded this packet
                self._cancel_relay(key)
                return
            if self.is_sink or key in self._seen_data:
                return
            if not self.cfg.routing.enable_cooperation or self.cfg.routing.strategy != "cooperative":
                return

            estimates = self.estimator.get_all_estimates(t)
            backoff_s = self.routing.on_overhear(
                node_id=self.node_id,
                local_gradient=self.neighbor_table.gradient,
                local_energy_ratio=self.energy.energy_ratio,
                local_queue_ratio=self.mac.queue_load_ratio,
                pkt=pkt,
                neighbors=self.neighbor_table.neighbors,
                estimates=estimates,
                t=t,
            )
            if backoff_s is not None and key not in self._pending_relays:
                self._canceled_relays.discard(key)
                proc = self.env.process(self._relay_after_backoff(key, pkt, backoff_s))
                self._pending_relays[key] = proc

    def _cancel_relay(self, key: tuple[int, int]) -> None:
        self._canceled_relays.add(key)
        self._pending_relays.pop(key, None)

    def _relay_after_backoff(self, key: tuple[int, int], pkt: Packet, backoff_s: float):
        yield self.env.timeout(backoff_s)
        self._pending_relays.pop(key, None)
        if key in self._canceled_relays or not self.is_alive or key in self._seen_data:
            return
        self._seen_data.add(key)

        estimates = self.estimator.get_all_estimates(self.env.now)
        decision = self.routing.select_next_hop(
            node_id=self.node_id,
            local_gradient=self.neighbor_table.gradient,
            pkt=pkt,
            neighbors=self.neighbor_table.neighbors,
            estimates=estimates,
            t=self.env.now,
        )
        if decision.next_hop_id is None:
            return

        self.last_next_hop = decision.next_hop_id
        self.last_used_relay = True
        relay_pkt = Packet(
            pkt_id=self.alloc_pkt_id(),
            pkt_type=PacketType.DATA,
            src_id=self.node_id,
            dst_id=decision.next_hop_id,
            origin_id=pkt.origin_id,
            final_dst_id=pkt.final_dst_id,
            seq_num=pkt.seq_num,
            bits=pkt.bits,
            created_at_s=pkt.created_at_s,
            hop_count=pkt.hop_count + 1,
            is_relay_tx=True,
            relay_id=self.node_id,
            path_history=list(pkt.path_history) + [self.node_id],
        )
        self.mac.enqueue(relay_pkt)
