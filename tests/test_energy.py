"""Unit tests for EnergyModel verified against hand-calculated values."""

import math
import pytest

from wsn.config import EnergyConfig
from wsn.energy import EnergyModel


def test_crossover_and_tx_energy_hand_calculated():
    cfg = EnergyConfig(
        initial_energy_j=1.0,
        e_elec_j_per_bit=50e-9,
        eps_fs_j_per_bit_m2=10e-12,
        eps_mp_j_per_bit_m4=0.0013e-12,
        p_idle_w=0.001,
        p_sleep_w=1e-6,
    )
    em = EnergyModel(cfg)
    # Hand calculation: sqrt(10e-12 / 0.0013e-12) = sqrt(7692.307692...) ≈ 87.70580193 m
    assert em.d_crossover_m == pytest.approx(math.sqrt(10.0 / 0.0013))

    # Free-space TX: 1000 bits at d = 20 m (< 87.7 m)
    # E_tx = 1000 * 50e-9 + 1000 * 10e-12 * 20^2 = 5e-5 + 4e-6 = 5.4e-5 J
    assert em.tx_energy(1000, 20.0) == pytest.approx(5.4e-5)

    # Multipath TX: 1000 bits at d = 100 m (>= 87.7 m)
    # E_tx = 1000 * 50e-9 + 1000 * 0.0013e-12 * 100^4 = 5e-5 + 1.3e-4 = 1.8e-4 J
    assert em.tx_energy(1000, 100.0) == pytest.approx(1.8e-4)


def test_rx_overhear_idle_sleep_and_death():
    cfg = EnergyConfig(
        initial_energy_j=1e-3,  # 1 mJ
        e_elec_j_per_bit=50e-9,
        p_idle_w=0.001,
        p_sleep_w=1e-6,
    )
    em = EnergyModel(cfg)
    assert em.is_alive

    # RX 1000 bits: 50e-6 J
    em.consume_rx(1000)
    assert em.rx_data_j == pytest.approx(5e-5)

    # Overhear 500 bits: 2.5e-5 J
    em.consume_overhear(500)
    assert em.overhear_j == pytest.approx(2.5e-5)

    # Control TX & RX
    em.consume_control_tx(256, 10.0)
    em.consume_control_rx(256)
    assert em.tx_ctrl_j > 0.0
    assert em.rx_ctrl_j == pytest.approx(256 * 50e-9)

    # Sleep 1.0 s: 1e-6 J
    em.consume_sleep(1.0)
    assert em.sleep_j == pytest.approx(1e-6)

    # Idle 2.0 s: 0.002 J > remaining -> node dies at 0.0
    em.consume_idle(2.0)
    assert em.residual_j == 0.0
    assert em.is_alive is False

    # Further consumption has no effect
    assert em.consume_rx(1000) == 0.0
