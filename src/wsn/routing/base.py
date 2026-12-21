"""Abstract routing strategy interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from wsn.types import LinkEstimate, NeighborInfo, Packet, RouteDecision


class RoutingStrategy(ABC):
    """Base interface for all baseline and cooperative routing protocols."""

    @abstractmethod
    def select_next_hop(
        self,
        node_id: int,
        local_gradient: float,
        pkt: Packet,
        neighbors: dict[int, NeighborInfo],
        estimates: dict[int, LinkEstimate],
        t: float,
    ) -> RouteDecision:
        """Choose immediate next hop (and optional relay candidates)."""

    def on_overhear(
        self,
        node_id: int,
        local_gradient: float,
        local_energy_ratio: float,
        local_queue_ratio: float,
        pkt: Packet,
        neighbors: dict[int, NeighborInfo],
        estimates: dict[int, LinkEstimate],
        t: float,
    ) -> Optional[float]:
        """Return relay backoff delay (seconds) if node should cooperatively relay, else None."""
        return None

    def record_route_change_count(self) -> int:
        return 0
