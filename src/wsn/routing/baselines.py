"""Baseline routing strategies: Direct, MinHop, ETX, and RandomRelay."""

from __future__ import annotations

import numpy as np

from wsn.routing.base import RoutingStrategy
from wsn.types import LinkEstimate, NeighborInfo, Packet, RouteDecision


class _TrackedBase(RoutingStrategy):
    def __init__(self, sink_id: int = 0) -> None:
        self.sink_id = sink_id
        self._last_next_hop: int | None = None
        self.route_changes: int = 0

    def _track(self, next_hop: int | None) -> None:
        if next_hop is not None and self._last_next_hop is not None and next_hop != self._last_next_hop:
            self.route_changes += 1
        if next_hop is not None:
            self._last_next_hop = next_hop

    def record_route_change_count(self) -> int:
        return self.route_changes


class DirectRouting(_TrackedBase):
    """Always transmits directly to the sink."""

    def select_next_hop(
        self,
        node_id: int,
        local_gradient: float,
        pkt: Packet,
        neighbors: dict[int, NeighborInfo],
        estimates: dict[int, LinkEstimate],
        t: float,
    ) -> RouteDecision:
        self._track(self.sink_id)
        est = estimates.get(self.sink_id)
        prr = est.prr_forward if est is not None else 0.5
        return RouteDecision(next_hop_id=self.sink_id, expected_direct_prr=prr)


class MinHopRouting(_TrackedBase):
    """Selects neighbor with smallest gradient (hop count) to sink, tie-breaking by PRR."""

    def select_next_hop(
        self,
        node_id: int,
        local_gradient: float,
        pkt: Packet,
        neighbors: dict[int, NeighborInfo],
        estimates: dict[int, LinkEstimate],
        t: float,
    ) -> RouteDecision:
        if self.sink_id in neighbors:
            self._track(self.sink_id)
            est = estimates.get(self.sink_id)
            return RouteDecision(next_hop_id=self.sink_id, expected_direct_prr=est.prr_forward if est else 0.8)

        candidates = [
            (nid, info)
            for nid, info in neighbors.items()
            if info.gradient < local_gradient and nid not in pkt.path_history
        ]
        if not candidates:
            return RouteDecision(next_hop_id=None)

        def key_fn(item: tuple[int, NeighborInfo]) -> tuple[float, float]:
            nid, info = item
            est = estimates.get(nid)
            prr = est.prr_forward if est else 0.5
            return (info.gradient, -prr)

        best_nid, _ = min(candidates, key=key_fn)
        self._track(best_nid)
        est = estimates.get(best_nid)
        return RouteDecision(next_hop_id=best_nid, expected_direct_prr=est.prr_forward if est else 0.5)


class ETXRouting(_TrackedBase):
    """Selects neighbor minimizing local ETX + neighbor gradient."""

    def select_next_hop(
        self,
        node_id: int,
        local_gradient: float,
        pkt: Packet,
        neighbors: dict[int, NeighborInfo],
        estimates: dict[int, LinkEstimate],
        t: float,
    ) -> RouteDecision:
        candidates = [
            (nid, info)
            for nid, info in neighbors.items()
            if info.gradient < local_gradient and nid not in pkt.path_history
        ]
        if not candidates:
            if self.sink_id in neighbors:
                self._track(self.sink_id)
                est = estimates.get(self.sink_id)
                return RouteDecision(next_hop_id=self.sink_id, expected_direct_prr=est.prr_forward if est else 0.5)
            return RouteDecision(next_hop_id=None)

        def cost_fn(item: tuple[int, NeighborInfo]) -> float:
            nid, info = item
            est = estimates.get(nid)
            etx = est.etx if est is not None else 2.0
            return etx + info.gradient

        best_nid, _ = min(candidates, key=cost_fn)
        self._track(best_nid)
        est = estimates.get(best_nid)
        return RouteDecision(next_hop_id=best_nid, expected_direct_prr=est.prr_forward if est else 0.5)


class RandomRelayRouting(_TrackedBase):
    """Randomly picks a neighbor with positive progress to the sink."""

    def __init__(self, rng: np.random.Generator, sink_id: int = 0) -> None:
        super().__init__(sink_id=sink_id)
        self.rng = rng

    def select_next_hop(
        self,
        node_id: int,
        local_gradient: float,
        pkt: Packet,
        neighbors: dict[int, NeighborInfo],
        estimates: dict[int, LinkEstimate],
        t: float,
    ) -> RouteDecision:
        candidates = [
            nid
            for nid, info in neighbors.items()
            if info.gradient < local_gradient and nid not in pkt.path_history
        ]
        if not candidates:
            if self.sink_id in neighbors:
                self._track(self.sink_id)
                return RouteDecision(next_hop_id=self.sink_id, expected_direct_prr=0.5)
            return RouteDecision(next_hop_id=None)

        chosen = int(candidates[int(self.rng.integers(0, len(candidates)))])
        self._track(chosen)
        est = estimates.get(chosen)
        return RouteDecision(next_hop_id=chosen, expected_direct_prr=est.prr_forward if est else 0.5)
