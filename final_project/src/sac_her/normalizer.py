"""Running mean/std normalizer, as used in the HER baselines code. Updated once per
cycle from the transitions just collected (including HER-relabelled goals), and
applied to both the raw observation and the goal before they're concatenated and
fed to the actor/critic.
"""
from __future__ import annotations

import numpy as np


class Normalizer:
    def __init__(self, dim: int, eps: float = 1e-2, clip: float = 5.0):
        self.dim = dim
        self.eps = eps
        self.clip = clip
        self.sum = np.zeros(dim, dtype=np.float64)
        self.sumsq = np.zeros(dim, dtype=np.float64)
        self.count = 0.0
        self.mean = np.zeros(dim, dtype=np.float32)
        self.std = np.ones(dim, dtype=np.float32)

    def update(self, x: np.ndarray) -> None:
        x = x.reshape(-1, self.dim)
        self.sum += x.sum(axis=0)
        self.sumsq += (x ** 2).sum(axis=0)
        self.count += x.shape[0]
        self._recompute()

    def _recompute(self) -> None:
        if self.count < 1:
            return
        mean = self.sum / self.count
        var = np.maximum(self.sumsq / self.count - mean ** 2, self.eps ** 2)
        self.mean = mean.astype(np.float32)
        self.std = np.sqrt(var).astype(np.float32)

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / self.std, -self.clip, self.clip)

    def state_dict(self) -> dict:
        return {"sum": self.sum, "sumsq": self.sumsq, "count": self.count,
                "mean": self.mean, "std": self.std}

    def load_state_dict(self, d: dict) -> None:
        self.sum = d["sum"]
        self.sumsq = d["sumsq"]
        self.count = d["count"]
        self.mean = d["mean"]
        self.std = d["std"]
