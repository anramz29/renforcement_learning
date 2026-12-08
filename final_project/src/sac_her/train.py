"""Training loop. Schedule follows the HER paper's single-worker setup: each epoch is
`n_cycles` cycles of (collect n_episodes_per_cycle episodes, then n_updates_per_cycle
gradient steps), followed by a deterministic-policy evaluation.
"""
from __future__ import annotations

import csv
import os
import random
import time

import numpy as np
import torch

from sac_her.config import Config, parse_config
from sac_her.envs import compute_reward, make_env, space_dims
from sac_her.normalizer import Normalizer
from sac_her.replay_buffer import EpisodeBuffer
from sac_her.sac import SACAgent


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_state(obs, goal, obs_norm: Normalizer, goal_norm: Normalizer) -> np.ndarray:
    return np.concatenate([obs_norm.normalize(obs), goal_norm.normalize(goal)], axis=-1)


def rollout_episode(env, agent, obs_norm, goal_norm, deterministic: bool, episode_len: int):
    obs_dict, _ = env.reset()
    g = obs_dict["desired_goal"].astype(np.float32)
    obs_hist = [obs_dict["observation"].astype(np.float32)]
    ag_hist = [obs_dict["achieved_goal"].astype(np.float32)]
    g_hist, action_hist = [], []
    success = 0.0

    for _ in range(episode_len):
        state = make_state(obs_hist[-1], g, obs_norm, goal_norm)
        action = agent.act(state, deterministic=deterministic)
        obs_dict, _, _, _, info = env.step(action)
        obs_hist.append(obs_dict["observation"].astype(np.float32))
        ag_hist.append(obs_dict["achieved_goal"].astype(np.float32))
        g_hist.append(g)
        action_hist.append(action.astype(np.float32))
        success = float(info.get("is_success", 0.0))

    return {
        "obs": np.stack(obs_hist), "ag": np.stack(ag_hist),
        "g": np.stack(g_hist), "action": np.stack(action_hist),
        "success": success,
    }


def evaluate(env, agent, obs_norm, goal_norm, n_episodes: int, episode_len: int) -> float:
    successes = []
    for _ in range(n_episodes):
        ep = rollout_episode(env, agent, obs_norm, goal_norm, deterministic=True, episode_len=episode_len)
        successes.append(ep["success"])
    return float(np.mean(successes))


def train(cfg: Config) -> str:
    set_seed(cfg.seed)
    torch.set_num_threads(cfg.torch_threads)

    train_env = make_env(cfg.env_id, cfg.reward_mode, seed=cfg.seed)
    eval_env = make_env(cfg.env_id, cfg.reward_mode, seed=cfg.seed + 1000)
    dims = space_dims(train_env)

    obs_norm = Normalizer(dims["obs_dim"], eps=cfg.norm_eps, clip=cfg.norm_clip)
    goal_norm = Normalizer(dims["goal_dim"], eps=cfg.norm_eps, clip=cfg.norm_clip)

    reward_fn = lambda ag, g: compute_reward(train_env, ag, g)
    buffer = EpisodeBuffer(
        capacity_episodes=cfg.buffer_size_episodes, episode_len=cfg.max_episode_steps,
        obs_dim=dims["obs_dim"], goal_dim=dims["goal_dim"], action_dim=dims["action_dim"],
        reward_fn=reward_fn, use_her=cfg.use_her, her_k=cfg.her_k,
        her_strategy=cfg.her_strategy, seed=cfg.seed,
    )

    agent = SACAgent(dims["obs_dim"] + dims["goal_dim"], dims["action_dim"], cfg, device=cfg.device)

    run_dir = os.path.join(cfg.out_dir, cfg.exp_name, f"seed{cfg.seed}")
    os.makedirs(run_dir, exist_ok=True)
    cfg.save(os.path.join(run_dir, "config.yaml"))
    csv_path = os.path.join(run_dir, "progress.csv")
    fieldnames = ["epoch", "env_steps", "eval_success", "train_success",
                  "critic_loss", "actor_loss", "alpha_loss", "alpha", "mean_q", "entropy", "wall_time_s"]
    csv_file = open(csv_path, "w", newline="")
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()

    env_steps = 0
    t_start = time.time()

    for epoch in range(cfg.n_epochs):
        train_successes = []
        last_info = {}
        for _cycle in range(cfg.n_cycles):
            cycle_obs, cycle_g = [], []
            for _ep in range(cfg.n_episodes_per_cycle):
                episode = rollout_episode(train_env, agent, obs_norm, goal_norm,
                                           deterministic=False, episode_len=cfg.max_episode_steps)
                buffer.add_episode(episode["obs"], episode["ag"], episode["g"], episode["action"])
                train_successes.append(episode["success"])
                cycle_obs.append(episode["obs"])
                cycle_g.append(episode["g"])
                cycle_g.append(episode["ag"][:-1])
                env_steps += cfg.max_episode_steps

            obs_norm.update(np.concatenate(cycle_obs, axis=0))
            goal_norm.update(np.concatenate(cycle_g, axis=0))

            if len(buffer) >= 1:
                for _ in range(cfg.n_updates_per_cycle):
                    batch = buffer.sample(cfg.batch_size)
                    state = make_state(batch["obs"], batch["goal"], obs_norm, goal_norm)
                    next_state = make_state(batch["next_obs"], batch["next_goal"], obs_norm, goal_norm)
                    last_info = agent.update({
                        "state": state, "action": batch["action"],
                        "reward": batch["reward"], "next_state": next_state,
                    })

        eval_success = evaluate(eval_env, agent, obs_norm, goal_norm,
                                 cfg.n_eval_episodes, cfg.max_episode_steps)

        if epoch % cfg.log_every == 0 or epoch == cfg.n_epochs - 1:
            row = {
                "epoch": epoch, "env_steps": env_steps,
                "eval_success": eval_success, "train_success": float(np.mean(train_successes)),
                "critic_loss": last_info.get("critic_loss", float("nan")),
                "actor_loss": last_info.get("actor_loss", float("nan")),
                "alpha_loss": last_info.get("alpha_loss", float("nan")),
                "alpha": last_info.get("alpha", float("nan")),
                "mean_q": last_info.get("mean_q", float("nan")),
                "entropy": last_info.get("entropy", float("nan")),
                "wall_time_s": time.time() - t_start,
            }
            writer.writerow(row)
            csv_file.flush()
            print(f"[{cfg.exp_name} seed{cfg.seed}] epoch {epoch}/{cfg.n_epochs} "
                  f"steps={env_steps} eval_success={eval_success:.2f} "
                  f"train_success={row['train_success']:.2f} alpha={row['alpha']:.3f}")

    csv_file.close()
    if cfg.save_model:
        torch.save({
            "agent": agent.state_dict(),
            "obs_norm": obs_norm.state_dict(),
            "goal_norm": goal_norm.state_dict(),
        }, os.path.join(run_dir, "model.pt"))

    train_env.close()
    eval_env.close()
    return run_dir


if __name__ == "__main__":
    cfg = parse_config()
    train(cfg)
