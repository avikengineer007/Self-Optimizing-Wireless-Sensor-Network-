"""Generate Matplotlib summary plots with 95% CI error bars from results/summary.csv."""

from __future__ import annotations

import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def load_summary(csv_path: str | Path) -> list[dict[str, str]]:
    with open(csv_path, "r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _plot_grouped_bar(
    rows: list[dict[str, str]],
    scenarios: list[str],
    strategies: list[str],
    metric_prefix: str,
    ylabel: str,
    title: str,
    out_file: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(scenarios))
    width = 0.8 / max(1, len(strategies))

    for i, st in enumerate(strategies):
        means = []
        cis = []
        for sc in scenarios:
            match = [r for r in rows if r["scenario"] == sc and r["strategy"] == st]
            if match:
                means.append(float(match[0][f"{metric_prefix}_mean"]))
                cis.append(float(match[0][f"{metric_prefix}_ci95"]))
            else:
                means.append(0.0)
                cis.append(0.0)
        offset = (i - (len(strategies) - 1) / 2.0) * width
        ax.bar(x + offset, means, width, yerr=cis, capsize=3, label=st)

    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(ncol=3, fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)


def generate_all_plots(summary_csv: str | Path = "results/summary.csv", out_dir: str | Path = "results/plots") -> None:
    rows = load_summary(summary_csv)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    main_scenarios = ["static_25", "mobile_25", "failure_25", "interference_25", "uneven_traffic_25", "het_energy_25"]
    main_strategies = ["direct", "min_hop", "etx", "random_relay", "proposed_rule", "proposed_bandit"]

    _plot_grouped_bar(
        rows, main_scenarios, main_strategies,
        "pdr", "Packet Delivery Ratio", "PDR Across Scenarios (95% CI)", out_path / "pdr_scenarios.png"
    )
    _plot_grouped_bar(
        rows, main_scenarios, main_strategies,
        "energy_per_delivered_j", "Energy / Delivered Packet (J)", "Energy Efficiency Across Scenarios (95% CI)", out_path / "energy_per_pkt.png"
    )
    _plot_grouped_bar(
        rows, ["static_25", "scale_50", "scale_100"], main_strategies,
        "pdr", "Packet Delivery Ratio", "Scalability: 25, 50, 100 Nodes (95% CI)", out_path / "scale_pdr.png"
    )
    ablation_strategies = ["ablation_no_energy", "ablation_no_coop", "ablation_no_adapt", "proposed_rule", "proposed_bandit"]
    _plot_grouped_bar(
        rows, ["static_25", "interference_25", "het_energy_25"], ablation_strategies,
        "pdr", "Packet Delivery Ratio", "Ablation Study: Component Contributions (95% CI)", out_path / "ablation_pdr.png"
    )
    _plot_grouped_bar(
        rows, main_scenarios, main_strategies,
        "delay_p95_s", "p95 End-to-End Delay (s)", "95th Percentile End-to-End Delay (95% CI)", out_path / "delay_p95.png"
    )


if __name__ == "__main__":
    generate_all_plots()
    print("Generated plots in results/plots/")
