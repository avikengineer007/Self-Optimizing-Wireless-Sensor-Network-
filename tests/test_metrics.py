"""Unit tests for metrics computation and 95% confidence intervals."""

import math
import pytest

from experiments.run_experiments import mean_and_ci95
from wsn.metrics import compute_metrics


def test_compute_metrics_values():
    m = compute_metrics(
        packets_generated=10,
        delivered_delays_s=[0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08],
        initial_energies_j=[2.0, 2.0],
        residual_energies_j=[1.8, 1.6],
        time_to_first_death_s=None,
        time_to_partition_s=None,
        control_packets_tx=4,
        data_packets_tx=10,
        control_bits_tx=1024,
        data_bits_tx=10240,
        total_route_changes=3,
        sim_duration_s=1800.0,
        alive_nodes_end=2,
    )
    assert m.pdr == pytest.approx(0.8)
    assert m.delay_median_s == pytest.approx(0.045)
    assert m.total_energy_consumed_j == pytest.approx(0.6)
    assert m.energy_per_delivered_j == pytest.approx(0.6 / 8.0)
    assert m.control_overhead_ratio == pytest.approx(0.1)
    assert m.route_changes_per_hour == pytest.approx(6.0)


def test_mean_and_ci95():
    mean, ci = mean_and_ci95([1.0, 2.0, 3.0, 4.0])
    assert mean == pytest.approx(2.5)
    std = math.sqrt(((1.5**2) * 2 + (0.5**2) * 2) / 3.0)
    assert ci == pytest.approx(1.96 * std / math.sqrt(4.0))
