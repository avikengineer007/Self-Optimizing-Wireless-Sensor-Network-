"""Signal-quality-based selective decode-and-forward cooperative routing."""

from __future__ import annotations

from typing import Optional
import numpy as np

from wsn.config import EnergyConfig, RoutingConfig
from wsn.optimization.bandit import LinUCBBandit
from wsn.routing.base import RoutingStrategy
from wsn.types import LinkEstimate, NeighborInfo, Packet, RouteDecision


class CooperativeRouting(RoutingStrategy):
    """Score-based cooperative routing with hysteresis, hold time, and priority relay backoff."""

    def __init__(
        self,
        cfg: RoutingConfig,
        energy_cfg: EnergyConfig,
        sink_id: int = 0,
        rng: Optional[np.random.Generator] = None,
        bandit: Optional[LinUCBBandit] = None,
    ) -> None:
        self.cfg = cfg
        self.energy_cfg = energy_cfg
        self.sink_id = sink_id
        self.rng = rng or np.random.default_rng(0)
        self.bandit = bandit

        self._current_next_hop: Optional[int] = None
        self._last_switch_t: float = -1e9
        self.route_changes: int = 0
        self._pending_bandit_ctx: dict[tuple[int, int], np.ndarray] = {}

    def record_route_change_count(self) -> int:
        return self.route_changes

    def score_candidate(
        self,
        local_gradient: float,
        cand_info: NeighborInfo,
        est_src_to_cand: Optional[LinkEstimate],
        max_progress: float,
        second_hop_prr: Optional[float] = None,
    ) -> float:
        """Compute normalized weighted score in [0, 1] for a candidate next-hop or relay."""
        w = self.cfg.weights
        w_q = w.link_quality
        w_e = w.residual_energy if self.cfg.enable_energy_term else 0.0
        w_l = w.queue_load
        w_p = w.progress
        w_sum = max(w_q + w_e + w_l + w_p, 1e-9)

        prr_1 = est_src_to_cand.prr_forward if est_src_to_cand is not None else 0.5
        conf_1 = est_src_to_cand.confidence if est_src_to_cand is not None else 0.5
        q_term = prr_1 * (0.5 + 0.5 * conf_1)
        if second_hop_prr is not None:
            q_term *= second_hop_prr

        e_term = max(0.0, min(1.0, cand_info.residual_energy_ratio))
        l_term = max(0.0, min(1.0, 1.0 - cand_info.queue_load_ratio))
        progress = max(0.0, local_gradient - cand_info.gradient)
        p_term = progress / max(max_progress, 1e-6)

        raw = w_q * q_term + w_e * e_term + w_l * l_term + w_p * p_term
        return max(0.0, min(1.0, raw / w_sum))

    def _expected_tx_energy_per_pkt(self, prr: float, bits: int = 1024) -> float:
        prr_c = max(0.05, min(1.0, prr))
        # Nominal per-hop TX+RX energy (using typical 35m free-space distance for local estimate)
        e_hop = bits * (2.0 * self.energy_cfg.e_elec_j_per_bit + self.energy_cfg.eps_fs_j_per_bit_m2 * (35.0 ** 2))
        return e_hop / prr_c

    def select_next_hop(
        self,
        node_id: int,
        local_gradient: float,
        pkt: Packet,
        neighbors: dict[int, NeighborInfo],
        estimates: dict[int, LinkEstimate],
        t: float,
    ) -> RouteDecision:
        candidates = [
            (nid, info)
            for nid, info in neighbors.items()
            if info.gradient < local_gradient and nid not in pkt.path_history
        ]
        if not candidates:
            if self.sink_id in neighbors and self.sink_id not in pkt.path_history:
                candidates = [(self.sink_id, neighbors[self.sink_id])]
            else:
                return RouteDecision(next_hop_id=None)

        max_prog = max(max(0.0, local_gradient - info.gradient) for _, info in candidates)
        scores: dict[int, float] = {}
        contexts: dict[int, np.ndarray] = {}
        for nid, info in candidates:
            scores[nid] = self.score_candidate(
                local_gradient=local_gradient,
                cand_info=info,
                est_src_to_cand=estimates.get(nid),
                max_progress=max_prog,
            )
            if self.bandit is not None:
                contexts[nid] = LinUCBBandit.build_context(
                    local_gradient=local_gradient,
                    info=info,
                    est=estimates.get(nid),
                    max_progress=max_prog,
                )

        if self.bandit is not None and contexts:
            best_nid = self.bandit.select_candidate(contexts)
            self._pending_bandit_ctx[(pkt.origin_id, pkt.seq_num)] = contexts[best_nid]
        else:
            best_nid = max(scores, key=lambda k: scores[k])
        best_score = scores[best_nid]

        # Hysteresis and minimum hold time
        chosen_nid = best_nid
        if self._current_next_hop is not None and self._current_next_hop in scores:
            curr_nid = self._current_next_hop
            curr_score = scores[curr_nid]
            hold_elapsed = (t - self._last_switch_t) >= self.cfg.min_hold_time_s
            margin_ok = best_score > (curr_score + self.cfg.hysteresis_margin)
            if curr_nid != best_nid and not (hold_elapsed and margin_ok):
                chosen_nid = curr_nid

        if self._current_next_hop is not None and chosen_nid != self._current_next_hop:
            self.route_changes += 1
            self._last_switch_t = t
        elif self._current_next_hop is None:
            self._last_switch_t = t
        self._current_next_hop = chosen_nid

        est_direct = estimates.get(chosen_nid)
        direct_prr = est_direct.prr_forward if est_direct is not None else 0.5
        e_direct = self._expected_tx_energy_per_pkt(direct_prr, pkt.bits)

        # Estimate best cooperative 2-hop energy using best alternative neighbor
        alt_prrs = [
            estimates[nid].prr_forward
            for nid, _ in candidates
            if nid != chosen_nid and nid in estimates
        ]
        if alt_prrs:
            best_r_prr = max(alt_prrs)
            # Relay transmits only when direct fails (prob 1 - direct_prr)
            e_coop = self._expected_tx_energy_per_pkt(best_r_prr, pkt.bits) + (1.0 - direct_prr) * self._expected_tx_energy_per_pkt(0.85, pkt.bits)
        else:
            e_coop = e_direct

        use_coop = False
        if self.cfg.enable_cooperation:
            use_coop = (direct_prr < self.cfg.coop_prr_threshold) or (e_coop < e_direct)

        return RouteDecision(
            next_hop_id=chosen_nid,
            relay_candidates=[nid for nid, _ in candidates if nid != chosen_nid],
            use_cooperation=use_coop,
            expected_direct_prr=direct_prr,
            expected_direct_energy_j=e_direct,
            expected_coop_energy_j=e_coop,
            chosen_score=scores[chosen_nid],
        )

    def on_overhear(
        self,
        node_id: int,
        local_gradient: float,
        local_energy_ratio: float,
        local_queue_ratio: float,
        pkt: Packet,
        neighbors: dict[int, NeighborInfo],
        estimates: dict[int, LinkEstimate],
        t: float,
    ) -> Optional[float]:
        if not self.cfg.enable_cooperation:
            return None
        if node_id in pkt.path_history or node_id == pkt.dst_id:
            return None

        src_info = neighbors.get(pkt.src_id)
        if src_info is None:
            return None

        # Must have strictly positive progress toward the sink compared to the transmitter
        if local_gradient >= src_info.gradient:
            return None

        # Must also have a valid next-hop toward the sink
        downstream = [
            (nid, info)
            for nid, info in neighbors.items()
            if info.gradient < local_gradient and nid not in pkt.path_history
        ]
        if not downstream:
            return None

        # Check cooperation trigger: direct link from src->dst is weak or relay helps
        est_src = estimates.get(pkt.src_id)
        prr_src_to_me = est_src.prr_reverse if est_src is not None else 0.7
        best_down_nid, best_down_info = min(downstream, key=lambda item: item[1].gradient)
        est_down = estimates.get(best_down_nid)
        prr_me_to_down = est_down.prr_forward if est_down is not None else 0.7

        # Relay's own score
        self_info = NeighborInfo(
            neighbor_id=node_id,
            gradient=local_gradient,
            residual_energy_ratio=local_energy_ratio,
            queue_load_ratio=local_queue_ratio,
            last_seen_s=t,
        )
        max_prog = max(1.0, src_info.gradient - local_gradient)
        score = self.score_candidate(
            local_gradient=src_info.gradient,
            cand_info=self_info,
            est_src_to_cand=est_src,
            max_progress=max_prog,
            second_hop_prr=prr_me_to_down,
        )

        # Priority-based backoff: wait for direct ACK (~0.85 ms) + score-priority delay + jitter
        ack_wait_s = 0.00085
        jitter = float(self.rng.uniform(0.0, self.cfg.relay_jitter_max_s))
        backoff = ack_wait_s + self.cfg.relay_backoff_max_s * (1.0 - score) + jitter
        return backoff
