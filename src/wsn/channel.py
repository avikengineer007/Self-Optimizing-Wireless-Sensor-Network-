"""Wireless channel model: path loss, directional shadowing, AR(1) fading,
Gilbert-Elliott burst loss, interference events, and SNR-based packet reception.

This module is strictly simulator-internal; protocol code must never access it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional
import numpy as np

from wsn.config import ChannelConfig
from wsn.types import ReceptionResult


def dbm_to_mw(dbm: float) -> float:
    return 10.0 ** (dbm / 10.0)


def mw_to_dbm(mw: float) -> float:
    if mw <= 0.0:
        return -float("inf")
    return 10.0 * math.log10(mw)


def compute_ber_oqpsk(snr_linear: float) -> float:
    """Coherent BPSK/O-QPSK BER approximation: 0.5 * erfc(sqrt(gamma))."""
    if snr_linear <= 0.0:
        return 0.5
    return 0.5 * math.erfc(math.sqrt(snr_linear))


def compute_per(snr_linear: float, pkt_bits: int) -> float:
    """Packet error rate from bit error rate and packet length in bits."""
    if pkt_bits <= 0:
        return 0.0
    ber = compute_ber_oqpsk(snr_linear)
    ber = min(max(ber, 0.0), 1.0)
    return 1.0 - (1.0 - ber) ** pkt_bits


@dataclass
class InterferenceBurst:
    start_s: float
    end_s: float
    x: float
    y: float
    radius_m: float
    power_dbm: float


class ChannelModel:
    """Physical wireless channel with asymmetric links, fading, and burst loss."""

    def __init__(self, cfg: ChannelConfig, rng: np.random.Generator) -> None:
        self.cfg = cfg
        self.rng = rng
        self._shadowing_db: dict[tuple[int, int], float] = {}
        self._fading_state: dict[tuple[int, int], tuple[float, float]] = {}  # (last_t, f_db)
        self._ge_bad: dict[tuple[int, int], bool] = {}
        self._bursts: list[InterferenceBurst] = []

    def add_interference_burst(self, burst: InterferenceBurst) -> None:
        self._bursts.append(burst)

    def clear_interference_bursts(self) -> None:
        self._bursts.clear()

    def path_loss_db(self, distance_m: float) -> float:
        d = max(distance_m, self.cfg.d0_m)
        return self.cfg.pl_d0_db + 10.0 * self.cfg.path_loss_exponent * math.log10(d / self.cfg.d0_m)

    def get_shadowing_db(self, src_id: int, dst_id: int) -> float:
        """Directional log-normal shadowing (asymmetric: (u,v) != (v,u))."""
        key = (src_id, dst_id)
        if key not in self._shadowing_db:
            if self.cfg.shadowing_std_db <= 0.0:
                self._shadowing_db[key] = 0.0
            else:
                self._shadowing_db[key] = float(self.rng.normal(0.0, self.cfg.shadowing_std_db))
        return self._shadowing_db[key]

    def step_fading_db(self, src_id: int, dst_id: int, t: float) -> float:
        """Time-varying AR(1) Gauss-Markov fading in dB."""
        if self.cfg.fading_std_db <= 0.0:
            return 0.0
        key = (src_id, dst_id)
        if key not in self._fading_state:
            f_db = float(self.rng.normal(0.0, self.cfg.fading_std_db))
            self._fading_state[key] = (t, f_db)
            return f_db

        last_t, prev_f = self._fading_state[key]
        dt = max(0.0, t - last_t)
        if dt == 0.0:
            return prev_f
        rho = self.cfg.fading_ar_coeff ** min(dt, 10.0)
        innov_std = math.sqrt(max(0.0, 1.0 - rho * rho)) * self.cfg.fading_std_db
        f_db = rho * prev_f + float(self.rng.normal(0.0, innov_std))
        self._fading_state[key] = (t, f_db)
        return f_db

    def step_gilbert_elliott(self, src_id: int, dst_id: int) -> bool:
        """Advance per-link Gilbert-Elliott Markov chain; returns True if in Bad state."""
        key = (src_id, dst_id)
        in_bad = self._ge_bad.get(key, False)
        u = float(self.rng.random())
        if not in_bad:
            if u < self.cfg.ge_p_gb:
                in_bad = True
        else:
            if u < self.cfg.ge_p_bg:
                in_bad = False
        self._ge_bad[key] = in_bad
        return in_bad

    def external_interference_mw(self, dst_pos: tuple[float, float], t: float) -> float:
        total_mw = 0.0
        for b in self._bursts:
            if b.start_s <= t <= b.end_s:
                dist = math.hypot(dst_pos[0] - b.x, dst_pos[1] - b.y)
                if dist <= b.radius_m:
                    total_mw += dbm_to_mw(b.power_dbm)
        return total_mw

    def compute_rx_power_dbm(
        self,
        src_id: int,
        dst_id: int,
        distance_m: float,
        tx_power_dbm: Optional[float] = None,
        t: float = 0.0,
        include_fading: bool = True,
    ) -> float:
        p_tx = self.cfg.tx_power_dbm if tx_power_dbm is None else tx_power_dbm
        pl = self.path_loss_db(distance_m)
        shad = self.get_shadowing_db(src_id, dst_id)
        fad = self.step_fading_db(src_id, dst_id, t) if include_fading else 0.0
        return p_tx - pl - shad + fad

    def compute_snr_linear(
        self,
        rx_power_dbm: float,
        interference_mw: float = 0.0,
    ) -> float:
        rx_mw = dbm_to_mw(rx_power_dbm)
        noise_mw = dbm_to_mw(self.cfg.noise_floor_dbm)
        return rx_mw / (noise_mw + max(0.0, interference_mw))

    def attempt_reception(
        self,
        src_id: int,
        dst_id: int,
        distance_m: float,
        pkt_bits: int,
        dst_pos: tuple[float, float],
        t: float,
        concurrent_interference_mw: float = 0.0,
        tx_power_dbm: Optional[float] = None,
    ) -> ReceptionResult:
        rx_dbm = self.compute_rx_power_dbm(
            src_id=src_id,
            dst_id=dst_id,
            distance_m=distance_m,
            tx_power_dbm=tx_power_dbm,
            t=t,
            include_fading=True,
        )
        ext_mw = self.external_interference_mw(dst_pos, t)
        total_interf_mw = concurrent_interference_mw + ext_mw
        snr_lin = self.compute_snr_linear(rx_dbm, total_interf_mw)
        snr_db = 10.0 * math.log10(max(snr_lin, 1e-30))
        per = compute_per(snr_lin, pkt_bits)
        in_bad = self.step_gilbert_elliott(src_id, dst_id)

        p_success = 1.0 - per
        if in_bad:
            p_success *= (1.0 - self.cfg.ge_bad_loss_prob)

        success = float(self.rng.random()) < p_success
        return ReceptionResult(
            success=success,
            rssi_dbm=rx_dbm,
            snr_db=snr_db,
            per=per,
            ge_bad_state=in_bad,
        )
