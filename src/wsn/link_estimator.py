"""Node-local link estimator using only local RSSI, SNR, and packet/ACK outcomes.

Protocol code never reads the simulator's true channel state.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from wsn.config import LinkEstimatorConfig
from wsn.types import LinkEstimate


@dataclass
class _LinkState:
    rssi_ewma: float = -80.0
    snr_ewma: float = 10.0
    prr_fwd_ewma: float = 0.8
    prr_rev_ewma: float = 0.8
    tx_window: deque[int] = field(default_factory=deque)
    rx_seq_seen: deque[int] = field(default_factory=deque)
    last_seq: int | None = None
    last_obs_t: float = 0.0
    obs_count: int = 0
    initialized_rf: bool = False


class LinkEstimator:
    """Maintains EWMA link quality, ETX, confidence, and staleness per neighbor."""

    def __init__(self, cfg: LinkEstimatorConfig) -> None:
        self.cfg = cfg
        self._links: dict[int, _LinkState] = {}

    def _get_or_create(self, neighbor_id: int, t: float) -> _LinkState:
        if neighbor_id not in self._links:
            self._links[neighbor_id] = _LinkState(
                tx_window=deque(maxlen=self.cfg.window_size),
                rx_seq_seen=deque(maxlen=self.cfg.window_size),
                last_obs_t=t,
            )
        return self._links[neighbor_id]

    def record_rx(
        self,
        neighbor_id: int,
        rssi_dbm: float,
        snr_db: float,
        seq_num: int,
        t: float,
    ) -> None:
        st = self._get_or_create(neighbor_id, t)
        alpha = self.cfg.ewma_alpha
        if not st.initialized_rf:
            st.rssi_ewma = rssi_dbm
            st.snr_ewma = snr_db
            st.initialized_rf = True
        else:
            st.rssi_ewma = (1.0 - alpha) * st.rssi_ewma + alpha * rssi_dbm
            st.snr_ewma = (1.0 - alpha) * st.snr_ewma + alpha * snr_db

        # Estimate reverse PRR from sequence number continuity if sequential
        if st.last_seq is not None and seq_num > st.last_seq:
            gap = seq_num - st.last_seq
            if gap == 1:
                sample_rev = 1.0
            else:
                sample_rev = 1.0 / min(gap, self.cfg.window_size)
            st.prr_rev_ewma = (1.0 - alpha) * st.prr_rev_ewma + alpha * sample_rev
        else:
            # Successful RX still boosts reverse PRR slightly
            st.prr_rev_ewma = (1.0 - alpha) * st.prr_rev_ewma + alpha * 1.0

        st.last_seq = seq_num
        st.last_obs_t = t
        st.obs_count += 1

    def record_tx_outcome(self, neighbor_id: int, acked: bool, t: float) -> None:
        st = self._get_or_create(neighbor_id, t)
        st.tx_window.append(1 if acked else 0)
        window_prr = sum(st.tx_window) / len(st.tx_window)
        alpha = self.cfg.ewma_alpha
        st.prr_fwd_ewma = (1.0 - alpha) * st.prr_fwd_ewma + alpha * window_prr
        st.last_obs_t = t
        st.obs_count += 1

    def get_estimate(self, neighbor_id: int, t: float) -> LinkEstimate | None:
        st = self._links.get(neighbor_id)
        if st is None:
            return None
        staleness = max(0.0, t - st.last_obs_t)
        prr_fwd = max(self.cfg.min_prr, min(1.0, st.prr_fwd_ewma))
        prr_rev = max(self.cfg.min_prr, min(1.0, st.prr_rev_ewma))
        etx = 1.0 / max(prr_fwd * prr_rev, self.cfg.min_prr)
        conf_obs = 1.0 - math.exp(-st.obs_count / max(self.cfg.confidence_n0, 1e-6))
        conf_stale = math.exp(-staleness / max(self.cfg.staleness_tau_s, 1e-6))
        confidence = max(0.0, min(1.0, conf_obs * conf_stale))

        return LinkEstimate(
            neighbor_id=neighbor_id,
            rssi_ewma_dbm=st.rssi_ewma,
            snr_ewma_db=st.snr_ewma,
            prr_forward=prr_fwd,
            prr_reverse=prr_rev,
            etx=etx,
            confidence=confidence,
            staleness_s=staleness,
            obs_count=st.obs_count,
        )

    def get_all_estimates(self, t: float) -> dict[int, LinkEstimate]:
        out: dict[int, LinkEstimate] = {}
        for nid in list(self._links.keys()):
            est = self.get_estimate(nid, t)
            if est is not None:
                out[nid] = est
        return out
