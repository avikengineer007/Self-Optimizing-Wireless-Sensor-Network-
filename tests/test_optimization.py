"""Unit and integration tests for RuleBasedOptimizer and LinUCBBandit."""

import numpy as np
import pytest

from wsn.config import OptimizationConfig, RoutingConfig, SimConfig
from wsn.optimization.bandit import LinUCBBandit
from wsn.optimization.rule_based import RuleBasedOptimizer
from wsn.simulator import Simulator


def test_rule_based_optimizer_adapts_weights_and_threshold():
    ocfg = OptimizationConfig(pdr_target=0.90, energy_imbalance_threshold=0.20, weight_step=0.05, threshold_step=0.05)
    rcfg = RoutingConfig(coop_prr_threshold=0.75)
    opt = RuleBasedOptimizer(ocfg, rcfg)

    snap = opt.step(t=20.0, recent_pdr=0.60, energy_cv=0.35)
    # Threshold increased from 0.75 -> 0.80
    assert snap.coop_prr_threshold == pytest.approx(0.80)
    # Weights still sum to 1.0
    total_w = snap.w_link_quality + snap.w_residual_energy + snap.w_queue_load + snap.w_progress
    assert total_w == pytest.approx(1.0)


def test_linucb_bandit_learns_better_arm():
    ocfg = OptimizationConfig(bandit_alpha=0.1)
    bandit = LinUCBBandit(ocfg, dim=5)
    x_good = np.array([0.95, 0.9, 0.9, 1.0, 1.0])
    x_bad = np.array([0.20, 0.2, 0.2, 0.2, 0.2])

    for _ in range(15):
        bandit.update(x_good, delivered=True, energy_norm=0.1, delay_norm=0.05)
        bandit.update(x_bad, delivered=False, energy_norm=0.5, delay_norm=0.5)

    chosen = bandit.select_candidate({1: x_good, 2: x_bad})
    assert chosen == 1


@pytest.mark.parametrize("opt_mode", ["rule_based", "bandit"])
def test_self_optimization_end_to_end(opt_mode: str):
    cfg = SimConfig(seed=44, num_nodes=12, area_width_m=90.0, area_height_m=90.0, sink_pos=(45.0, 45.0), sim_duration_s=30.0)
    cfg.routing.strategy = "cooperative"
    cfg.optimization.mode = opt_mode
    cfg.optimization.window_s = 10.0
    sim = Simulator(cfg)
    m = sim.run()
    assert m.packets_generated > 0
    assert m.packets_delivered > 0
    if opt_mode == "rule_based":
        assert sim.rule_optimizer is not None and len(sim.rule_optimizer.history) >= 2
    else:
        assert sim.bandit_optimizer is not None and sim.bandit_optimizer.updates > 0
