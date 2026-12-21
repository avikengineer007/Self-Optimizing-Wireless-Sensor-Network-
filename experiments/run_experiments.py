"""Multi-seed experiment runner (30+ evaluation seeds, 95% CIs, baselines, ablations, scenarios)."""

from __future__ import annotations

import argparse
import csv
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any
import numpy as np

from wsn.config import SimConfig, load_config
from wsn.simulator import Simulator


STRATEGIES: dict[str, dict[str, Any]] = {
    "direct": {"routing": {"strategy": "direct"}, "optimization": {"mode": "none"}},
    "min_hop": {"routing": {"strategy": "min_hop"}, "optimization": {"mode": "none"}},
    "etx": {"routing": {"strategy": "etx"}, "optimization": {"mode": "none"}},
    "random_relay": {"routing": {"strategy": "random_relay"}, "optimization": {"mode": "none"}},
    "ablation_no_energy": {
        "routing": {"strategy": "cooperative", "enable_energy_term": False, "enable_cooperation": True},
        "optimization": {"mode": "rule_based"},
    },
    "ablation_no_coop": {
        "routing": {"strategy": "cooperative", "enable_energy_term": True, "enable_cooperation": False},
        "optimization": {"mode": "rule_based"},
    },
    "ablation_no_adapt": {
        "routing": {"strategy": "cooperative", "enable_energy_term": True, "enable_cooperation": True},
        "optimization": {"mode": "none"},
    },
    "proposed_rule": {
        "routing": {"strategy": "cooperative", "enable_energy_term": True, "enable_cooperation": True},
        "optimization": {"mode": "rule_based"},
    },
    "proposed_bandit": {
        "routing": {"strategy": "cooperative", "enable_energy_term": True, "enable_cooperation": True},
        "optimization": {"mode": "bandit"},
    },
}


SCENARIOS: dict[str, dict[str, Any]] = {
    "static_25": {"num_nodes": 25, "area_width_m": 120.0, "area_height_m": 120.0, "sink_pos": [60.0, 60.0]},
    "scale_50": {"num_nodes": 50, "area_width_m": 160.0, "area_height_m": 160.0, "sink_pos": [80.0, 80.0]},
    "scale_100": {"num_nodes": 100, "area_width_m": 200.0, "area_height_m": 200.0, "sink_pos": [100.0, 100.0]},
    "mobile_25": {
        "num_nodes": 25,
        "area_width_m": 120.0,
        "area_height_m": 120.0,
        "sink_pos": [60.0, 60.0],
        "mobility_speed_mps": 0.8,
    },
    "failure_25": {
        "num_nodes": 25,
        "area_width_m": 120.0,
        "area_height_m": 120.0,
        "sink_pos": [60.0, 60.0],
        "failure_time_s": 12.0,
        "failure_count": 4,
    },
    "interference_25": {
        "num_nodes": 25,
        "area_width_m": 120.0,
        "area_height_m": 120.0,
        "sink_pos": [60.0, 60.0],
        "interference_bursts": [
            {"start_s": 10.0, "end_s": 20.0, "x": 60.0, "y": 60.0, "radius_m": 50.0, "power_dbm": -75.0}
        ],
    },
    "uneven_traffic_25": {
        "num_nodes": 25,
        "area_width_m": 120.0,
        "area_height_m": 120.0,
        "sink_pos": [60.0, 60.0],
        "uneven_traffic": True,
    },
    "het_energy_25": {
        "num_nodes": 25,
        "area_width_m": 120.0,
        "area_height_m": 120.0,
        "sink_pos": [60.0, 60.0],
        "heterogeneous_energy": True,
    },
}


def _run_single(task: tuple[str, str, int, float, str | None]) -> dict[str, Any]:
    scenario_name, strategy_name, seed, sim_duration_s, config_path = task
    overrides: dict[str, Any] = {
        "seed": seed,
        "sim_duration_s": sim_duration_s,
        **SCENARIOS[scenario_name],
        "routing": STRATEGIES[strategy_name]["routing"],
        "optimization": STRATEGIES[strategy_name]["optimization"],
    }
    cfg = load_config(config_path, overrides=overrides)
    sim = Simulator(cfg)
    m = sim.run()
    row = asdict(m)
    row["scenario"] = scenario_name
    row["strategy"] = strategy_name
    row["seed"] = seed
    return row


def mean_and_ci95(values: list[float]) -> tuple[float, float]:
    clean = [v for v in values if v is not None and not math.isnan(v) and not math.isinf(v)]
    if not clean:
        return (float("nan"), float("nan"))
    arr = np.asarray(clean, dtype=float)
    mean = float(np.mean(arr))
    if len(arr) < 2:
        return (mean, 0.0)
    ci = 1.96 * float(np.std(arr, ddof=1)) / math.sqrt(len(arr))
    return (mean, ci)


def run_suite(
    num_seeds: int = 30,
    start_seed: int = 1000,
    sim_duration_s: float = 80.0,
    out_dir: str | Path = "results",
    config_path: str | None = "configs/default.yaml",
    workers: int = 4,
) -> Path:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    seeds = list(range(start_seed, start_seed + num_seeds))
    tasks = [
        (sc_name, st_name, s, sim_duration_s, config_path)
        for sc_name in SCENARIOS
        for st_name in STRATEGIES
        for s in seeds
    ]

    rows: list[dict[str, Any]] = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, row in enumerate(pool.map(_run_single, tasks), 1):
                rows.append(row)
                if i % 90 == 0:
                    print(f"Progress: {i}/{len(tasks)} runs complete", flush=True)
    else:
        for i, t in enumerate(tasks, 1):
            rows.append(_run_single(t))
            if i % 90 == 0:
                print(f"Progress: {i}/{len(tasks)} runs complete", flush=True)

    raw_csv = out_path / "raw_runs.csv"
    fieldnames = list(rows[0].keys())
    with open(raw_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Aggregate summary with 95% CI
    metric_cols = [
        "pdr",
        "delay_median_s",
        "delay_p95_s",
        "energy_per_delivered_j",
        "residual_energy_variance",
        "control_overhead_ratio",
        "route_changes_per_hour",
        "alive_nodes_end",
    ]
    summary_rows: list[dict[str, Any]] = []
    for sc_name in SCENARIOS:
        for st_name in STRATEGIES:
            sub = [r for r in rows if r["scenario"] == sc_name and r["strategy"] == st_name]
            s_row: dict[str, Any] = {"scenario": sc_name, "strategy": st_name, "n_seeds": len(sub)}
            for mc in metric_cols:
                m_val, ci_val = mean_and_ci95([r[mc] for r in sub])
                s_row[f"{mc}_mean"] = m_val
                s_row[f"{mc}_ci95"] = ci_val
            summary_rows.append(s_row)

    summary_csv = out_path / "summary.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    return summary_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Run WSN multi-seed evaluation suite.")
    parser.add_argument("--seeds", type=int, default=30, help="Number of evaluation seeds (>=30).")
    parser.add_argument("--start-seed", type=int, default=1000, help="Starting evaluation seed (disjoint from tuning).")
    parser.add_argument("--duration", type=float, default=80.0, help="Simulation duration per run (seconds).")
    parser.add_argument("--out-dir", type=str, default="results", help="Output directory.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes.")
    args = parser.parse_args()

    summary_csv = run_suite(
        num_seeds=args.seeds,
        start_seed=args.start_seed,
        sim_duration_s=args.duration,
        out_dir=args.out_dir,
        workers=args.workers,
    )
    print(f"Saved summary to {summary_csv}")


if __name__ == "__main__":
    main()
