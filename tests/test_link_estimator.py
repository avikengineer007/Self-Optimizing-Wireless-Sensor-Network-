"""Unit tests for LinkEstimator (local-only observations, EWMA, confidence, staleness)."""

import math
import pytest

from wsn.config import LinkEstimatorConfig
from wsn.link_estimator import LinkEstimator


def test_ewma_and_etx():
    cfg = LinkEstimatorConfig(ewma_alpha=0.5, window_size=4, min_prr=0.05, confidence_n0=5.0, staleness_tau_s=10.0)
    est = LinkEstimator(cfg)
    est.record_rx(neighbor_id=2, rssi_dbm=-70.0, snr_db=20.0, seq_num=1, t=1.0)
    est.record_rx(neighbor_id=2, rssi_dbm=-80.0, snr_db=10.0, seq_num=2, t=2.0)

    le = est.get_estimate(2, t=2.0)
    assert le is not None
    # EWMA: 0.5 * (-70) + 0.5 * (-80) = -75.0
    assert le.rssi_ewma_dbm == pytest.approx(-75.0)
    assert le.snr_ewma_db == pytest.approx(15.0)
    assert le.staleness_s == pytest.approx(0.0)

    # Record 2 ACKs and 2 losses -> window PRR = 0.5
    est.record_tx_outcome(2, True, 3.0)
    est.record_tx_outcome(2, False, 3.5)
    le2 = est.get_estimate(2, t=3.5)
    assert le2 is not None
    assert le2.etx >= 1.0


def test_confidence_and_staleness_decay():
    cfg = LinkEstimatorConfig(confidence_n0=2.0, staleness_tau_s=10.0)
    est = LinkEstimator(cfg)
    est.record_rx(3, -65.0, 25.0, 1, t=0.0)
    est.record_rx(3, -65.0, 25.0, 2, t=0.0)

    fresh = est.get_estimate(3, t=0.0)
    stale = est.get_estimate(3, t=10.0)
    assert fresh is not None and stale is not None
    expected_fresh = 1.0 - math.exp(-2.0 / 2.0)
    assert fresh.confidence == pytest.approx(expected_fresh)
    assert stale.staleness_s == pytest.approx(10.0)
    assert stale.confidence == pytest.approx(expected_fresh * math.exp(-1.0))
