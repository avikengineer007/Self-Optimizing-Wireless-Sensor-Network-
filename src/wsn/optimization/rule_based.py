"""Rule-based self-optimization controller adjusting routing weights and cooperation threshold."""

from __future__ import annotations

from dataclasses import dataclass
from wsn.config import OptimizationConfig, RoutingConfig


@dataclass
class OptimizationSnapshot:
    t: float
    recent_pdr: float
    energy_cv: float
    w_link_quality: float
    w_residual_energy: float
    w_queue_load: float
    w_progress: float
    coop_prr_threshold: float


class RuleBasedOptimizer:
    """Adjusts routing weights and cooperation threshold from recent PDR and energy imbalance."""

    def __init__(self, opt_cfg: OptimizationConfig, routing_cfg: RoutingConfig) -> None:
        self.opt_cfg = opt_cfg
        self.routing_cfg = routing_cfg
        self.history: list[OptimizationSnapshot] = []

    def step(self, t: float, recent_pdr: float, energy_cv: float) -> OptimizationSnapshot:
        w = self.routing_cfg.weights
        step = self.opt_cfg.weight_step
        t_step = self.opt_cfg.threshold_step

        if recent_pdr < self.opt_cfg.pdr_target:
            w.link_quality += step
            self.routing_cfg.coop_prr_threshold = min(
                0.95, self.routing_cfg.coop_prr_threshold + t_step
            )
        else:
            # Slightly relax cooperation threshold when PDR is healthy to save relay energy
            self.routing_cfg.coop_prr_threshold = max(
                0.50, self.routing_cfg.coop_prr_threshold - 0.5 * t_step
            )

        if energy_cv > self.opt_cfg.energy_imbalance_threshold:
            w.residual_energy += step
            w.queue_load += 0.5 * step

        # Clamp and normalize weights
        w.link_quality = max(0.05, min(0.70, w.link_quality))
        w.residual_energy = max(0.05, min(0.70, w.residual_energy))
        w.queue_load = max(0.05, min(0.70, w.queue_load))
        w.progress = max(0.05, min(0.70, w.progress))

        total = w.link_quality + w.residual_energy + w.queue_load + w.progress
        w.link_quality /= total
        w.residual_energy /= total
        w.queue_load /= total
        w.progress /= total

        snap = OptimizationSnapshot(
            t=t,
            recent_pdr=recent_pdr,
            energy_cv=energy_cv,
            w_link_quality=w.link_quality,
            w_residual_energy=w.residual_energy,
            w_queue_load=w.queue_load,
            w_progress=w.progress,
            coop_prr_threshold=self.routing_cfg.coop_prr_threshold,
        )
        self.history.append(snap)
        return snap
