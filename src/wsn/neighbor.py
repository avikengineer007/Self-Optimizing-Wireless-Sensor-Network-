"""Neighbor discovery with Trickle-like adaptive beacon intervals and routing gradient."""

from __future__ import annotations

from wsn.config import NeighborConfig
from wsn.link_estimator import LinkEstimator
from wsn.types import NeighborInfo


class NeighborTable:
    """Maintains discovered neighbors, Trickle beacon interval, and sink gradient."""

    def __init__(self, node_id: int, is_sink: bool, cfg: NeighborConfig) -> None:
        self.node_id = node_id
        self.is_sink = is_sink
        self.cfg = cfg
        self.neighbors: dict[int, NeighborInfo] = {}
        self.gradient: float = 0.0 if is_sink else float("inf")
        self.beacon_interval_s: float = cfg.trickle_i_min_s

    def reset_trickle(self) -> None:
        self.beacon_interval_s = self.cfg.trickle_i_min_s

    def step_trickle(self, consistent: bool) -> float:
        if consistent:
            self.beacon_interval_s = min(self.cfg.trickle_i_max_s, self.beacon_interval_s * 2.0)
        else:
            self.beacon_interval_s = self.cfg.trickle_i_min_s
        return self.beacon_interval_s

    def update_from_beacon(
        self,
        neighbor_id: int,
        gradient: float,
        energy_ratio: float,
        queue_ratio: float,
        t: float,
        estimator: LinkEstimator,
    ) -> bool:
        """Update neighbor table from a received beacon. Returns True if topology/gradient changed."""
        is_new = neighbor_id not in self.neighbors
        old_grad = self.gradient

        self.neighbors[neighbor_id] = NeighborInfo(
            neighbor_id=neighbor_id,
            gradient=gradient,
            residual_energy_ratio=energy_ratio,
            queue_load_ratio=queue_ratio,
            last_seen_s=t,
        )

        self.recompute_gradient(estimator, t)
        changed = is_new or (abs(self.gradient - old_grad) > 0.25)
        if changed:
            self.reset_trickle()
        return changed

    def mark_neighbor_dead(self, neighbor_id: int, estimator: LinkEstimator, t: float) -> None:
        if neighbor_id in self.neighbors:
            del self.neighbors[neighbor_id]
            self.recompute_gradient(estimator, t)
            self.reset_trickle()

    def prune_stale(self, t: float, max_age_s: float, estimator: LinkEstimator) -> None:
        stale_ids = [nid for nid, info in self.neighbors.items() if (t - info.last_seen_s) > max_age_s]
        if stale_ids:
            for nid in stale_ids:
                del self.neighbors[nid]
            self.recompute_gradient(estimator, t)
            self.reset_trickle()

    def recompute_gradient(self, estimator: LinkEstimator, t: float) -> float:
        if self.is_sink:
            self.gradient = 0.0
            return 0.0

        best = float("inf")
        for nid, info in self.neighbors.items():
            if info.gradient == float("inf"):
                continue
            if self.cfg.gradient_metric == "etx":
                est = estimator.get_estimate(nid, t)
                link_cost = est.etx if est is not None else 2.0
                cand = info.gradient + link_cost
            else:
                cand = info.gradient + 1.0
            if cand < best:
                best = cand
        self.gradient = best
        return self.gradient
