"""Contextual bandit (LinUCB) for adaptive next-hop / relay selection (no deep learning)."""

from __future__ import annotations

import math
import numpy as np

from wsn.config import OptimizationConfig
from wsn.types import LinkEstimate, NeighborInfo


class LinUCBBandit:
    """Shared-parameter LinUCB contextual bandit over candidate neighbor feature vectors."""

    def __init__(self, cfg: OptimizationConfig, dim: int = 5) -> None:
        self.cfg = cfg
        self.dim = dim
        self.A = np.eye(dim, dtype=float)
        self.b = np.zeros(dim, dtype=float)
        self._A_inv = np.eye(dim, dtype=float)
        self.updates: int = 0

    @staticmethod
    def build_context(
        local_gradient: float,
        info: NeighborInfo,
        est: LinkEstimate | None,
        max_progress: float,
    ) -> np.ndarray:
        prr = est.prr_forward if est is not None else 0.5
        e_norm = max(0.0, min(1.0, info.residual_energy_ratio))
        q_free = max(0.0, min(1.0, 1.0 - info.queue_load_ratio))
        prog = max(0.0, local_gradient - info.gradient) / max(max_progress, 1e-6)
        fresh = math.exp(-(est.staleness_s if est is not None else 10.0) / 30.0)
        return np.array([prr, e_norm, q_free, prog, fresh], dtype=float)

    def score_context(self, x: np.ndarray) -> float:
        theta = self._A_inv @ self.b
        exploit = float(theta @ x)
        explore = self.cfg.bandit_alpha * math.sqrt(max(0.0, float(x @ self._A_inv @ x)))
        return exploit + explore

    def select_candidate(self, contexts: dict[int, np.ndarray]) -> int:
        best_nid = max(contexts.keys(), key=lambda nid: self.score_context(contexts[nid]))
        return best_nid

    def update(self, x: np.ndarray, delivered: bool, energy_norm: float = 0.2, delay_norm: float = 0.1) -> float:
        reward = (1.0 if delivered else 0.0) - self.cfg.bandit_lambda_e * energy_norm - self.cfg.bandit_lambda_d * delay_norm
        self.A += np.outer(x, x)
        self.b += reward * x
        # Exact Sherman-Morrison rank-1 inverse update: O(d^2) instead of O(d^3) np.linalg.inv
        Ax = self._A_inv @ x
        denom = 1.0 + float(x @ Ax)
        self._A_inv -= np.outer(Ax, Ax) / denom
        self.updates += 1
        return reward
