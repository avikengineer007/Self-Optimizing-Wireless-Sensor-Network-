"""Simulation metrics computation (PDR, delay, energy, lifetime, overhead, churn)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class SimMetrics:
    packets_generated: int
    packets_delivered: int
    pdr: float
    delay_median_s: float
    delay_p95_s: float
    total_energy_consumed_j: float
    energy_per_delivered_j: float
    time_to_first_death_s: float | None
    time_to_partition_s: float | None
    residual_energy_variance: float
    residual_energy_cv: float
    control_packets_tx: int
    data_packets_tx: int
    control_overhead_ratio: float
    route_changes_per_hour: float
    alive_nodes_end: int


def compute_metrics(
    packets_generated: int,
    delivered_delays_s: list[float],
    initial_energies_j: list[float],
    residual_energies_j: list[float],
    time_to_first_death_s: float | None,
    time_to_partition_s: float | None,
    control_packets_tx: int,
    data_packets_tx: int,
    control_bits_tx: int,
    data_bits_tx: int,
    total_route_changes: int,
    sim_duration_s: float,
    alive_nodes_end: int,
) -> SimMetrics:
    delivered = len(delivered_delays_s)
    pdr = delivered / packets_generated if packets_generated > 0 else 0.0
    if delivered > 0:
        arr = np.asarray(delivered_delays_s, dtype=float)
        delay_med = float(np.median(arr))
        delay_p95 = float(np.percentile(arr, 95))
    else:
        delay_med = float("nan")
        delay_p95 = float("nan")

    total_consumed = float(sum(max(0.0, i - r) for i, r in zip(initial_energies_j, residual_energies_j)))
    e_per_pkt = total_consumed / delivered if delivered > 0 else float("inf")

    res_arr = np.asarray(residual_energies_j, dtype=float)
    res_var = float(np.var(res_arr)) if len(res_arr) > 0 else 0.0
    mean_res = float(np.mean(res_arr)) if len(res_arr) > 0 else 0.0
    res_cv = float(np.std(res_arr) / mean_res) if mean_res > 1e-12 else 0.0

    ctrl_ratio = control_bits_tx / max(data_bits_tx, 1)
    hours = max(sim_duration_s / 3600.0, 1e-9)
    churn_per_hr = total_route_changes / hours

    return SimMetrics(
        packets_generated=packets_generated,
        packets_delivered=delivered,
        pdr=pdr,
        delay_median_s=delay_med,
        delay_p95_s=delay_p95,
        total_energy_consumed_j=total_consumed,
        energy_per_delivered_j=e_per_pkt,
        time_to_first_death_s=time_to_first_death_s,
        time_to_partition_s=time_to_partition_s,
        residual_energy_variance=res_var,
        residual_energy_cv=res_cv,
        control_packets_tx=control_packets_tx,
        data_packets_tx=data_packets_tx,
        control_overhead_ratio=ctrl_ratio,
        route_changes_per_hour=churn_per_hr,
        alive_nodes_end=alive_nodes_end,
    )
