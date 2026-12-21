"""First-order radio energy model covering TX, RX, idle, sleep, overhearing,
and control packets. Nodes die immediately when residual energy reaches zero.
"""

from __future__ import annotations

import math
from typing import Optional

from wsn.config import EnergyConfig


class EnergyModel:
    """First-order radio energy accounting for a single sensor node."""

    def __init__(self, cfg: EnergyConfig, initial_energy_j: Optional[float] = None) -> None:
        self.cfg = cfg
        self.initial_j = cfg.initial_energy_j if initial_energy_j is None else float(initial_energy_j)
        self.residual_j = self.initial_j
        self.d_crossover_m = math.sqrt(cfg.eps_fs_j_per_bit_m2 / cfg.eps_mp_j_per_bit_m4)

        # Detailed energy breakdown (Joules)
        self.tx_data_j: float = 0.0
        self.tx_ctrl_j: float = 0.0
        self.rx_data_j: float = 0.0
        self.rx_ctrl_j: float = 0.0
        self.overhear_j: float = 0.0
        self.idle_j: float = 0.0
        self.sleep_j: float = 0.0

    @property
    def is_alive(self) -> bool:
        return self.residual_j > 0.0

    @property
    def energy_ratio(self) -> float:
        if self.initial_j <= 0.0:
            return 0.0
        return max(0.0, min(1.0, self.residual_j / self.initial_j))

    @property
    def total_consumed_j(self) -> float:
        return max(0.0, self.initial_j - self.residual_j)

    def tx_energy(self, bits: int, distance_m: float) -> float:
        if bits <= 0:
            return 0.0
        d = max(0.0, distance_m)
        elec = bits * self.cfg.e_elec_j_per_bit
        if d < self.d_crossover_m:
            amp = bits * self.cfg.eps_fs_j_per_bit_m2 * (d ** 2)
        else:
            amp = bits * self.cfg.eps_mp_j_per_bit_m4 * (d ** 4)
        return elec + amp

    def rx_energy(self, bits: int) -> float:
        if bits <= 0:
            return 0.0
        return bits * self.cfg.e_elec_j_per_bit

    def _deduct(self, amount_j: float) -> float:
        if not self.is_alive or amount_j <= 0.0:
            return 0.0
        actual = min(self.residual_j, amount_j)
        self.residual_j = max(0.0, self.residual_j - amount_j)
        return actual

    def consume_tx(self, bits: int, distance_m: float, is_control: bool = False) -> float:
        cost = self.tx_energy(bits, distance_m)
        actual = self._deduct(cost)
        if is_control:
            self.tx_ctrl_j += actual
        else:
            self.tx_data_j += actual
        return actual

    def consume_rx(self, bits: int, is_control: bool = False) -> float:
        cost = self.rx_energy(bits)
        actual = self._deduct(cost)
        if is_control:
            self.rx_ctrl_j += actual
        else:
            self.rx_data_j += actual
        return actual

    def consume_overhear(self, bits: int) -> float:
        cost = self.rx_energy(bits)
        actual = self._deduct(cost)
        self.overhear_j += actual
        return actual

    def consume_control_tx(self, bits: int, distance_m: float) -> float:
        return self.consume_tx(bits, distance_m, is_control=True)

    def consume_control_rx(self, bits: int) -> float:
        return self.consume_rx(bits, is_control=True)

    def consume_idle(self, duration_s: float) -> float:
        if duration_s <= 0.0:
            return 0.0
        cost = self.cfg.p_idle_w * duration_s
        actual = self._deduct(cost)
        self.idle_j += actual
        return actual

    def consume_sleep(self, duration_s: float) -> float:
        if duration_s <= 0.0:
            return 0.0
        cost = self.cfg.p_sleep_w * duration_s
        actual = self._deduct(cost)
        self.sleep_j += actual
        return actual
