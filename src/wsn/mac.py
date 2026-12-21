"""Simplified CSMA/CA MAC layer and shared wireless medium in SimPy."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Optional
import numpy as np
import simpy

from wsn.channel import ChannelModel, dbm_to_mw
from wsn.config import MACConfig
from wsn.types import Packet, PacketType, ReceptionResult

if TYPE_CHECKING:
    from wsn.node import SensorNode


@dataclass
class ActiveTransmission:
    tx_id: int
    src_id: int
    dst_id: int
    start_t: float
    end_t: float
    pkt: Packet
    tx_power_dbm: float


class WirelessMedium:
    """Shared wireless medium coordinating SimPy transmissions, collisions, and overhearing."""

    def __init__(
        self,
        env: simpy.Environment,
        channel: ChannelModel,
        positions: dict[int, tuple[float, float]],
        bitrate_bps: float,
        cca_threshold_dbm: float,
    ) -> None:
        self.env = env
        self.channel = channel
        self.positions = positions
        self.bitrate_bps = bitrate_bps
        self.cca_threshold_dbm = cca_threshold_dbm
        self.nodes: dict[int, SensorNode] = {}
        self.active_txs: list[ActiveTransmission] = []
        self._next_tx_id = 1

    def register_node(self, node: SensorNode) -> None:
        self.nodes[node.node_id] = node

    def distance(self, u: int, v: int) -> float:
        p1 = self.positions[u]
        p2 = self.positions[v]
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    def is_channel_busy(self, listener_id: int) -> bool:
        now = self.env.now
        for tx in self.active_txs:
            if tx.src_id == listener_id or tx.end_t <= now:
                continue
            d = self.distance(tx.src_id, listener_id)
            rx_dbm = self.channel.compute_rx_power_dbm(
                tx.src_id, listener_id, d, tx_power_dbm=tx.tx_power_dbm, t=now, include_fading=False
            )
            if rx_dbm >= self.cca_threshold_dbm:
                return True
        return False

    def _concurrent_interference_mw(self, exclude_tx_id: int, dst_id: int, t: float) -> float:
        interf_mw = 0.0
        for tx in self.active_txs:
            if tx.tx_id == exclude_tx_id or tx.src_id == dst_id or tx.end_t <= t:
                continue
            d = self.distance(tx.src_id, dst_id)
            rx_dbm = self.channel.compute_rx_power_dbm(
                tx.src_id, dst_id, d, tx_power_dbm=tx.tx_power_dbm, t=t, include_fading=False
            )
            interf_mw += dbm_to_mw(rx_dbm)
        return interf_mw

    def transmit(
        self,
        src_node: SensorNode,
        pkt: Packet,
        tx_power_dbm: float,
    ) -> simpy.events.Process:
        return self.env.process(self._tx_process(src_node, pkt, tx_power_dbm))

    def _tx_process(self, src_node: SensorNode, pkt: Packet, tx_power_dbm: float):
        tx_id = self._next_tx_id
        self._next_tx_id += 1
        dur = pkt.bits / self.bitrate_bps
        start_t = self.env.now
        end_t = start_t + dur

        # Compute nominal TX distance for energy model
        if pkt.dst_id >= 0 and pkt.dst_id in self.positions:
            tx_dist = self.distance(src_node.node_id, pkt.dst_id)
        else:
            tx_dist = 35.0  # Nominal beacon broadcast range

        is_ctrl = pkt.pkt_type != PacketType.DATA
        src_node.energy.consume_tx(pkt.bits, tx_dist, is_control=is_ctrl)
        src_node.on_tx_started(pkt, is_ctrl)

        if not src_node.is_alive:
            return

        active = ActiveTransmission(
            tx_id=tx_id,
            src_id=src_node.node_id,
            dst_id=pkt.dst_id,
            start_t=start_t,
            end_t=end_t,
            pkt=pkt,
            tx_power_dbm=tx_power_dbm,
        )
        self.active_txs.append(active)
        yield self.env.timeout(dur)

        # Deliver at end of frame
        now = self.env.now
        sense_cutoff_dbm = self.cca_threshold_dbm - 12.0
        src_x, src_y = self.positions[src_node.node_id]

        for nid, node in list(self.nodes.items()):
            if nid == src_node.node_id or not node.is_alive or node.mac.is_transmitting:
                continue
            dst_x, dst_y = self.positions[nid]
            d = math.hypot(src_x - dst_x, src_y - dst_y)
            is_intended = (pkt.dst_id == nid) or (pkt.dst_id == -1)
            # Fast range cutoff (~95m at 0 dBm, n=3.0) for non-intended overhearing
            if not is_intended and d > 95.0:
                continue
            approx_rx = self.channel.compute_rx_power_dbm(
                src_node.node_id, nid, d, tx_power_dbm=tx_power_dbm, t=now, include_fading=False
            )
            if not is_intended and approx_rx < sense_cutoff_dbm:
                continue

            interf_mw = self._concurrent_interference_mw(tx_id, nid, now)
            res: ReceptionResult = self.channel.attempt_reception(
                src_id=src_node.node_id,
                dst_id=nid,
                distance_m=d,
                pkt_bits=pkt.bits,
                dst_pos=self.positions[nid],
                t=now,
                concurrent_interference_mw=interf_mw,
                tx_power_dbm=tx_power_dbm,
            )

            if is_intended:
                node.energy.consume_rx(pkt.bits, is_control=is_ctrl)
                if res.success:
                    node.on_receive(pkt, res, now)
            else:
                node.energy.consume_overhear(pkt.bits)
                if res.success:
                    node.on_overhear(pkt, res, now)

        if active in self.active_txs:
            self.active_txs.remove(active)


class MACLayer:
    """Simplified CSMA/CA with bounded queue, ACKs, and retry limit."""

    def __init__(
        self,
        env: simpy.Environment,
        node: SensorNode,
        medium: WirelessMedium,
        cfg: MACConfig,
        rng: np.random.Generator,
        tx_power_dbm: float,
        ack_bits: int,
    ) -> None:
        self.env = env
        self.node = node
        self.medium = medium
        self.cfg = cfg
        self.rng = rng
        self.tx_power_dbm = tx_power_dbm
        self.ack_bits = ack_bits
        self.queue: deque[tuple[Packet, Optional[Callable[[bool], None]]]] = deque(maxlen=cfg.max_queue_size)
        self.is_transmitting: bool = False
        self._ack_events: dict[int, simpy.Event] = {}
        self._tx_wakeup = env.event()
        self.dropped_queue_full: int = 0
        self.dropped_retries: int = 0

    @property
    def queue_load_ratio(self) -> float:
        return len(self.queue) / max(1, self.cfg.max_queue_size)

    def enqueue(self, pkt: Packet, on_complete: Optional[Callable[[bool], None]] = None) -> bool:
        if not self.node.is_alive:
            return False
        if len(self.queue) >= self.cfg.max_queue_size:
            self.dropped_queue_full += 1
            return False
        self.queue.append((pkt, on_complete))
        if not self._tx_wakeup.triggered:
            self._tx_wakeup.succeed()
        return True

    def notify_ack(self, ack_for_pkt_id: int) -> None:
        ev = self._ack_events.get(ack_for_pkt_id)
        if ev is not None and not ev.triggered:
            ev.succeed(True)

    def send_ack(self, dst_id: int, pkt: Packet) -> None:
        if not self.node.is_alive:
            return
        ack = Packet(
            pkt_id=self.node.alloc_pkt_id(),
            pkt_type=PacketType.ACK,
            src_id=self.node.node_id,
            dst_id=dst_id,
            origin_id=pkt.origin_id,
            final_dst_id=pkt.final_dst_id,
            seq_num=pkt.seq_num,
            bits=self.ack_bits,
            created_at_s=self.env.now,
            ack_for_pkt_id=pkt.pkt_id,
            ack_for_origin=pkt.origin_id,
            ack_for_seq=pkt.seq_num,
        )
        self.env.process(self._send_ack_proc(ack))

    def _send_ack_proc(self, ack: Packet):
        yield self.env.timeout(0.00016)  # SIFS
        if not self.node.is_alive:
            return
        self.is_transmitting = True
        yield self.medium.transmit(self.node, ack, self.tx_power_dbm)
        self.is_transmitting = False

    def run(self):
        while self.node.is_alive:
            if not self.queue:
                self._tx_wakeup = self.env.event()
                yield self._tx_wakeup
                continue

            pkt, cb = self.queue.popleft()
            if not self.node.is_alive:
                break

            needs_ack = (pkt.pkt_type == PacketType.DATA) and (pkt.dst_id >= 0)
            max_attempts = (self.cfg.max_retries + 1) if needs_ack else 1
            delivered = False

            for attempt in range(max_attempts):
                if not self.node.is_alive:
                    break

                # CSMA/CA CCA + exponential backoff
                cca_ok = False
                for cca_try in range(self.cfg.max_cca_backoffs + 1):
                    if not self.medium.is_channel_busy(self.node.node_id):
                        cca_ok = True
                        break
                    cw = min(self.cfg.cw_max, self.cfg.cw_min * (2 ** cca_try))
                    slots = int(self.rng.integers(1, cw + 1))
                    yield self.env.timeout(slots * self.cfg.slot_time_s)

                if not cca_ok or not self.node.is_alive:
                    continue

                self.is_transmitting = True
                if needs_ack:
                    ack_ev = self.env.event()
                    self._ack_events[pkt.pkt_id] = ack_ev
                yield self.medium.transmit(self.node, pkt, self.tx_power_dbm)
                self.is_transmitting = False

                if not needs_ack:
                    delivered = True
                    break

                # Wait for ACK or timeout
                timeout_ev = self.env.timeout(self.cfg.ack_timeout_s)
                res = yield ack_ev | timeout_ev
                self._ack_events.pop(pkt.pkt_id, None)

                if ack_ev in res:
                    delivered = True
                    self.node.estimator.record_tx_outcome(pkt.dst_id, True, self.env.now)
                    break
                else:
                    self.node.estimator.record_tx_outcome(pkt.dst_id, False, self.env.now)

            if not delivered and needs_ack:
                self.dropped_retries += 1
            if cb is not None:
                cb(delivered)
