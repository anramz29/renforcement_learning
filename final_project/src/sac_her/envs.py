"""Fetch environment creation. Reward type (sparse/dense) is baked into the env at
construction, so `env.unwrapped.compute_reward` is always consistent with how the
env itself scores transitions -- this is what HER relabelling calls to recompute
rewards for a swapped goal.
"""
from __future__ import annotations

import gymnasium as gym
import gymnasium_robotics

_REGISTERED = False


def _ensure_registered() -> None:
    global _REGISTERED
    if not _REGISTERED:
        gym.register_envs(gymnasium_robotics)
        _REGISTERED = True


def make_env(env_id: str, reward_mode: str = "sparse", seed: int | None = None) -> gym.Env:
    _ensure_registered()
    assert reward_mode in ("sparse", "dense")
    env = gym.make(env_id, reward_type=reward_mode)
    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)
    return env


def space_dims(env: gym.Env) -> dict:
    obs_space = env.observation_space
    return {
        "obs_dim": obs_space["observation"].shape[0],
        "goal_dim": obs_space["achieved_goal"].shape[0],
        "action_dim": env.action_space.shape[0],
        "action_low": float(env.action_space.low[0]),
        "action_high": float(env.action_space.high[0]),
    }


def compute_reward(env: gym.Env, achieved_goal, goal, info=None):
    """Recompute reward for a (possibly relabelled) goal using the env's own reward fn."""
    return env.unwrapped.compute_reward(achieved_goal, goal, info or {})
