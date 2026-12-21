"""Unit tests for ChannelModel verified against hand-calculated values."""

import math
import numpy as np
import pytest

from wsn.channel import (
    ChannelModel,
    InterferenceBurst,
    compute_ber_oqpsk,
    compute_per,
    dbm_to_mw,
    mw_to_dbm,
)
from wsn.config import ChannelConfig


def test_dbm_mw_conversions():
    # 0 dBm = 1 mW; 10 dBm = 10 mW; -100 dBm = 1e-10 mW
    assert dbm_to_mw(0.0) == pytest.approx(1.0)
    assert dbm_to_mw(10.0) == pytest.approx(10.0)
    assert dbm_to_mw(-100.0) == pytest.approx(1e-10)
    assert mw_to_dbm(1.0) == pytest.approx(0.0)
    assert mw_to_dbm(10.0) == pytest.approx(10.0)


def test_path_loss_hand_calculated():
    cfg = ChannelConfig(d0_m=1.0, pl_d0_db=40.0, path_loss_exponent=3.0)
    ch = ChannelModel(cfg, np.random.default_rng(1))
    # At d = 1 m: PL = 40 + 30 * log10(1) = 40.0 dB
    assert ch.path_loss_db(1.0) == pytest.approx(40.0)
    # At d = 10 m: PL = 40 + 30 * log10(10) = 70.0 dB
    assert ch.path_loss_db(10.0) == pytest.approx(70.0)
    # At d = 100 m: PL = 40 + 30 * log10(100) = 100.0 dB
    assert ch.path_loss_db(100.0) == pytest.approx(100.0)


def test_snr_and_per_hand_calculated():
    # rx_dbm = -90 dBm -> 1e-9 mW; noise_floor = -100 dBm -> 1e-10 mW; SNR_lin = 10.0 (10 dB)
    cfg = ChannelConfig(
        tx_power_dbm=0.0,
        d0_m=1.0,
        pl_d0_db=40.0,
        path_loss_exponent=2.5,
        shadowing_std_db=0.0,
        fading_std_db=0.0,
        noise_floor_dbm=-100.0,
    )
    ch = ChannelModel(cfg, np.random.default_rng(2))
    # At d = 100 m, PL = 40 + 25*2 = 90 dB -> rx_dbm = -90 dBm
    rx_dbm = ch.compute_rx_power_dbm(1, 2, 100.0, include_fading=False)
    assert rx_dbm == pytest.approx(-90.0)
    snr_lin = ch.compute_snr_linear(rx_dbm, interference_mw=0.0)
    assert snr_lin == pytest.approx(10.0)

    # Hand-calculated BER = 0.5 * erfc(sqrt(10))
    expected_ber = 0.5 * math.erfc(math.sqrt(10.0))
    assert compute_ber_oqpsk(10.0) == pytest.approx(expected_ber)
    # Hand-calculated PER for 1024 bits
    expected_per = 1.0 - (1.0 - expected_ber) ** 1024
    assert compute_per(10.0, 1024) == pytest.approx(expected_per)


def test_asymmetric_shadowing():
    cfg = ChannelConfig(shadowing_std_db=4.0, fading_std_db=0.0)
    ch = ChannelModel(cfg, np.random.default_rng(7))
    s_12 = ch.get_shadowing_db(1, 2)
    s_21 = ch.get_shadowing_db(2, 1)
    assert s_12 != s_21
    # Same direction stays consistent
    assert ch.get_shadowing_db(1, 2) == s_12


def test_gilbert_elliott_transitions():
    # Force immediate transition G -> B with p_gb = 1.0, and stay in B with p_bg = 0.0
    cfg = ChannelConfig(ge_p_gb=1.0, ge_p_bg=0.0, ge_bad_loss_prob=1.0, shadowing_std_db=0.0, fading_std_db=0.0)
    ch = ChannelModel(cfg, np.random.default_rng(9))
    res = ch.attempt_reception(1, 2, 10.0, 128, (10.0, 0.0), t=1.0)
    assert res.ge_bad_state is True
    assert res.success is False


def test_interference_burst_reduces_snr():
    cfg = ChannelConfig(shadowing_std_db=0.0, fading_std_db=0.0, ge_p_gb=0.0, noise_floor_dbm=-100.0)
    ch = ChannelModel(cfg, np.random.default_rng(11))
    # Without burst at d=10m: rx=-70 dBm, noise=-100 dBm -> SNR=30 dB
    res_clean = ch.attempt_reception(1, 2, 10.0, 128, (10.0, 0.0), t=5.0)
    assert res_clean.snr_db == pytest.approx(30.0)

    # Add burst at (10, 0) with radius 20m and power -80 dBm (1e-8 mW >> 1e-10 mW noise)
    ch.add_interference_burst(InterferenceBurst(start_s=4.0, end_s=8.0, x=10.0, y=0.0, radius_m=20.0, power_dbm=-80.0))
    res_burst = ch.attempt_reception(1, 2, 10.0, 128, (10.0, 0.0), t=6.0)
    # SNR_lin = 1e-7 / (1e-10 + 1e-8) = 1e-7 / 1.01e-8 ≈ 9.90099 -> ~9.9568 dB
    expected_snr_db = 10.0 * math.log10(1e-7 / (1e-10 + 1e-8))
    assert res_burst.snr_db == pytest.approx(expected_snr_db, rel=1e-6)
