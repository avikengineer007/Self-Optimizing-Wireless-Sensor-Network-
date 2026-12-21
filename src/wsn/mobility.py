"""Slow random-waypoint / random-drift mobility model."""

from __future__ import annotations

import math
import numpy as np


class MobilityModel:
    """Moves non-sink nodes slowly within rectangular deployment bounds."""

    def __init__(
        self,
        width_m: float,
        height_m: float,
        speed_mps: float,
        rng: np.random.Generator,
    ) -> None:
        self.width_m = width_m
        self.height_m = height_m
        self.speed_mps = speed_mps
        self.rng = rng
        self._headings: dict[int, float] = {}

    def step(self, positions: dict[int, tuple[float, float]], dt_s: float, sink_id: int = 0) -> None:
        if self.speed_mps <= 0.0 or dt_s <= 0.0:
            return
        for nid, (x, y) in list(positions.items()):
            if nid == sink_id:
                continue
            if nid not in self._headings or self.rng.random() < 0.1:
                self._headings[nid] = float(self.rng.uniform(0.0, 2.0 * math.pi))
            theta = self._headings[nid]
            nx = x + self.speed_mps * dt_s * math.cos(theta)
            ny = y + self.speed_mps * dt_s * math.sin(theta)
            if nx < 0.0 or nx > self.width_m:
                theta = math.pi - theta
                nx = max(0.0, min(self.width_m, nx))
            if ny < 0.0 or ny > self.height_m:
                theta = -theta
                ny = max(0.0, min(self.height_m, ny))
            self._headings[nid] = theta
            positions[nid] = (nx, ny)
