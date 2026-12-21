"""YAML configuration loader and structured dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import yaml


@dataclass
class ChannelConfig:
    tx_power_dbm: float = 0.0
    d0_m: float = 1.0
    pl_d0_db: float = 40.0
    path_loss_exponent: float = 3.0
    shadowing_std_db: float = 3.0
    fading_ar_coeff: float = 0.8
    fading_std_db: float = 2.0
    noise_floor_dbm: float = -100.0
    ge_p_gb: float = 0.02
    ge_p_bg: float = 0.25
    ge_bad_loss_prob: float = 0.85


@dataclass
class EnergyConfig:
    initial_energy_j: float = 2.0
    e_elec_j_per_bit: float = 50.0e-9
    eps_fs_j_per_bit_m2: float = 10.0e-12
    eps_mp_j_per_bit_m4: float = 0.0013e-12
    p_idle_w: float = 0.001
    p_sleep_w: float = 1.0e-6


@dataclass
class MACConfig:
    max_queue_size: int = 32
    max_retries: int = 3
    max_cca_backoffs: int = 4
    slot_time_s: float = 0.00032
    cw_min: int = 4
    cw_max: int = 32
    ack_timeout_s: float = 0.003
    cca_threshold_dbm: float = -85.0


@dataclass
class LinkEstimatorConfig:
    ewma_alpha: float = 0.25
    window_size: int = 10
    min_prr: float = 0.05
    confidence_n0: float = 5.0
    staleness_tau_s: float = 30.0


@dataclass
class NeighborConfig:
    trickle_i_min_s: float = 2.0
    trickle_i_max_s: float = 32.0
    gradient_metric: str = "hop"


@dataclass
class RoutingWeights:
    link_quality: float = 0.40
    residual_energy: float = 0.25
    queue_load: float = 0.15
    progress: float = 0.20


@dataclass
class RoutingConfig:
    strategy: str = "cooperative"
    coop_prr_threshold: float = 0.75
    weights: RoutingWeights = field(default_factory=RoutingWeights)
    relay_backoff_max_s: float = 0.0025
    relay_jitter_max_s: float = 0.0002
    hysteresis_margin: float = 0.08
    min_hold_time_s: float = 10.0
    enable_energy_term: bool = True
    enable_cooperation: bool = True


@dataclass
class OptimizationConfig:
    mode: str = "rule_based"
    window_s: float = 20.0
    pdr_target: float = 0.90
    energy_imbalance_threshold: float = 0.25
    weight_step: float = 0.05
    threshold_step: float = 0.04
    bandit_alpha: float = 0.5
    bandit_lambda_e: float = 0.3
    bandit_lambda_d: float = 0.2


@dataclass
class SimConfig:
    seed: int = 42
    sim_duration_s: float = 300.0
    area_width_m: float = 150.0
    area_height_m: float = 150.0
    num_nodes: int = 25
    sink_pos: tuple[float, float] = (75.0, 75.0)
    traffic_interval_s: float = 2.0
    data_packet_bits: int = 1024
    ctrl_packet_bits: int = 256
    ack_packet_bits: int = 128
    bitrate_bps: float = 250000.0
    mobility_speed_mps: float = 0.0
    heterogeneous_energy: bool = False
    uneven_traffic: bool = False
    failure_time_s: float | None = None
    failure_count: int = 0
    interference_bursts: list[dict[str, Any]] = field(default_factory=list)
    channel: ChannelConfig = field(default_factory=ChannelConfig)
    energy: EnergyConfig = field(default_factory=EnergyConfig)
    mac: MACConfig = field(default_factory=MACConfig)
    link_estimator: LinkEstimatorConfig = field(default_factory=LinkEstimatorConfig)
    neighbor: NeighborConfig = field(default_factory=NeighborConfig)
    routing: RoutingConfig = field(default_factory=RoutingConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)


def _merge_dataclass(cls: type, data: dict[str, Any] | None) -> Any:
    if not data:
        return cls()
    kwargs: dict[str, Any] = {}
    for f_name, f_obj in cls.__dataclass_fields__.items():
        if f_name in data:
            val = data[f_name]
            if f_name == "weights" and isinstance(val, dict):
                kwargs[f_name] = RoutingWeights(**val)
            elif f_name == "sink_pos" and isinstance(val, list):
                kwargs[f_name] = (float(val[0]), float(val[1]))
            else:
                kwargs[f_name] = val
    return cls(**kwargs)


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> SimConfig:
    """Load SimConfig from YAML file with optional dictionary overrides."""
    raw: dict[str, Any] = {}
    if path is not None:
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
    if overrides:
        for k, v in overrides.items():
            if isinstance(v, dict) and isinstance(raw.get(k), dict):
                raw[k] = {**raw[k], **v}
            else:
                raw[k] = v

    return SimConfig(
        seed=raw.get("seed", 42),
        sim_duration_s=raw.get("sim_duration_s", 300.0),
        area_width_m=raw.get("area_width_m", 150.0),
        area_height_m=raw.get("area_height_m", 150.0),
        num_nodes=raw.get("num_nodes", 25),
        sink_pos=tuple(raw.get("sink_pos", [75.0, 75.0])),
        traffic_interval_s=raw.get("traffic_interval_s", 2.0),
        data_packet_bits=raw.get("data_packet_bits", 1024),
        ctrl_packet_bits=raw.get("ctrl_packet_bits", 256),
        ack_packet_bits=raw.get("ack_packet_bits", 128),
        bitrate_bps=raw.get("bitrate_bps", 250000.0),
        mobility_speed_mps=raw.get("mobility_speed_mps", 0.0),
        heterogeneous_energy=raw.get("heterogeneous_energy", False),
        uneven_traffic=raw.get("uneven_traffic", False),
        failure_time_s=raw.get("failure_time_s", None),
        failure_count=raw.get("failure_count", 0),
        interference_bursts=raw.get("interference_bursts", []),
        channel=_merge_dataclass(ChannelConfig, raw.get("channel")),
        energy=_merge_dataclass(EnergyConfig, raw.get("energy")),
        mac=_merge_dataclass(MACConfig, raw.get("mac")),
        link_estimator=_merge_dataclass(LinkEstimatorConfig, raw.get("link_estimator")),
        neighbor=_merge_dataclass(NeighborConfig, raw.get("neighbor")),
        routing=_merge_dataclass(RoutingConfig, raw.get("routing")),
        optimization=_merge_dataclass(OptimizationConfig, raw.get("optimization")),
    )
