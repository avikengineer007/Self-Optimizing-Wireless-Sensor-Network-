"""Shared data types for packets, observations, neighbors, and routing decisions."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class PacketType(str, Enum):
    DATA = "DATA"
    ACK = "ACK"
    BEACON = "BEACON"


@dataclass
class Packet:
    pkt_id: int
    pkt_type: PacketType
    src_id: int
    dst_id: int          # Immediate next-hop (or -1 for broadcast beacon)
    origin_id: int       # Original data source
    final_dst_id: int    # Sink ID (typically 0)
    seq_num: int
    bits: int
    created_at_s: float
    hop_count: int = 0
    is_relay_tx: bool = False
    relay_id: Optional[int] = None
    ack_for_pkt_id: Optional[int] = None
    ack_for_origin: Optional[int] = None
    ack_for_seq: Optional[int] = None
    beacon_gradient: float = float("inf")
    beacon_energy_ratio: float = 1.0
    beacon_queue_ratio: float = 0.0
    path_history: list[int] = field(default_factory=list)


@dataclass
class ReceptionResult:
    success: bool
    rssi_dbm: float
    snr_db: float
    per: float
    ge_bad_state: bool


@dataclass
class LinkEstimate:
    neighbor_id: int
    rssi_ewma_dbm: float
    snr_ewma_db: float
    prr_forward: float
    prr_reverse: float
    etx: float
    confidence: float
    staleness_s: float
    obs_count: int


@dataclass
class NeighborInfo:
    neighbor_id: int
    gradient: float
    residual_energy_ratio: float
    queue_load_ratio: float
    last_seen_s: float


@dataclass
class RouteDecision:
    next_hop_id: Optional[int]
    relay_candidates: list[int] = field(default_factory=list)
    use_cooperation: bool = False
    expected_direct_prr: float = 0.0
    expected_direct_energy_j: float = 0.0
    expected_coop_energy_j: float = 0.0
    chosen_score: float = 0.0
