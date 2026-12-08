"""Episode replay buffer with HER relabelling, following the HER paper / baselines
layout: store whole episodes, relabel at sample time rather than at insertion time.

For each sampled transition, with probability k/(k+1) the desired goal is replaced
by an achieved goal from the same episode (a later step for "future", the episode's
last step for "final"), and the reward is recomputed from scratch with the env's own
`compute_reward`. With use_her=False (or her_k=0) nothing is ever relabelled, so this
buffer also serves as plain experience replay for the SAC-only baseline.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

RewardFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


class EpisodeBuffer:
    def __init__(self, capacity_episodes: int, episode_len: int, obs_dim: int,
                 goal_dim: int, action_dim: int, reward_fn: RewardFn,
                 use_her: bool = True, her_k: int = 4, her_strategy: str = "future",
                 seed: int = 0):
        assert her_strategy in ("future", "final")
        self.capacity = capacity_episodes
        self.T = episode_len
        self.reward_fn = reward_fn
        self.use_her = use_her and her_k > 0
        self.her_k = her_k
        self.her_prob = her_k / (her_k + 1) if self.use_her else 0.0
        self.her_strategy = her_strategy
        self.rng = np.random.default_rng(seed)

        self.obs = np.zeros((capacity_episodes, episode_len + 1, obs_dim), dtype=np.float32)
        self.ag = np.zeros((capacity_episodes, episode_len + 1, goal_dim), dtype=np.float32)
        self.g = np.zeros((capacity_episodes, episode_len, goal_dim), dtype=np.float32)
        self.actions = np.zeros((capacity_episodes, episode_len, action_dim), dtype=np.float32)

        self.size = 0
        self.ptr = 0

    def add_episode(self, obs, ag, g, actions) -> None:
        """obs, ag: (T+1, dim); g, actions: (T, dim)."""
        i = self.ptr
        self.obs[i] = obs
        self.ag[i] = ag
        self.g[i] = g
        self.actions[i] = actions
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict:
        ep_idx = self.rng.integers(0, self.size, size=batch_size)
        t_idx = self.rng.integers(0, self.T, size=batch_size)

        obs_t = self.obs[ep_idx, t_idx].copy()
        obs_tp1 = self.obs[ep_idx, t_idx + 1].copy()
        ag_tp1 = self.ag[ep_idx, t_idx + 1].copy()
        actions = self.actions[ep_idx, t_idx].copy()
        goals = self.g[ep_idx, t_idx].copy()

        if self.use_her:
            her_mask = self.rng.random(batch_size) < self.her_prob
            her_eps = ep_idx[her_mask]
            her_t = t_idx[her_mask]
            if self.her_strategy == "future":
                future_offset = self.rng.integers(0, self.T - her_t)
                future_t = her_t + 1 + future_offset
                future_t = np.minimum(future_t, self.T)
            else:  # final
                future_t = np.full_like(her_t, self.T)
            goals[her_mask] = self.ag[her_eps, future_t]

        rewards = self.reward_fn(ag_tp1, goals)
        return {
            "obs": obs_t,
            "goal": goals,
            "action": actions,
            "next_obs": obs_tp1,
            "next_goal": goals,  # goal is fixed within a transition; next-state goal-cond. input uses the same goal
            "reward": rewards.astype(np.float32).reshape(-1, 1),
        }

    def __len__(self) -> int:
        return self.size
