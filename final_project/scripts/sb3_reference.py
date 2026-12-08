"""Stable-Baselines3 SAC+HER on the same task, logging to the same CSV format as
train.py (env_steps, eval_success), so it can be overlaid in plot_results.py as an
implementation sanity check (risk mitigation step 2 in PLAN.md).
"""
import argparse
import csv
import os
import time

import gymnasium as gym
import gymnasium_robotics
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.her import HerReplayBuffer

gym.register_envs(gymnasium_robotics)


class CsvEvalCallback(BaseCallback):
    def __init__(self, eval_env, csv_path: str, eval_freq: int, n_eval_episodes: int = 10):
        super().__init__()
        self.eval_env = eval_env
        self.csv_path = csv_path
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self._last_eval = 0
        self._epoch = 0
        self.t_start = time.time()

    def _init_callback(self) -> None:
        self.f = open(self.csv_path, "w", newline="")
        self.writer = csv.DictWriter(self.f, fieldnames=["epoch", "env_steps", "eval_success", "wall_time_s"])
        self.writer.writeheader()

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_eval >= self.eval_freq:
            self._last_eval = self.num_timesteps
            successes = []
            for _ in range(self.n_eval_episodes):
                obs, _ = self.eval_env.reset()
                ep_success = 0.0
                for _ in range(50):
                    action, _ = self.model.predict(obs, deterministic=True)
                    obs, _, term, trunc, info = self.eval_env.step(action)
                    ep_success = float(info.get("is_success", 0.0))
                    if term or trunc:
                        break
                successes.append(ep_success)
            row = {"epoch": self._epoch, "env_steps": self.num_timesteps,
                   "eval_success": float(np.mean(successes)), "wall_time_s": time.time() - self.t_start}
            self.writer.writerow(row)
            self.f.flush()
            print(f"[sb3] steps={row['env_steps']} eval_success={row['eval_success']:.2f}", flush=True)
            self._epoch += 1
        return True

    def _on_training_end(self) -> None:
        self.f.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="FetchPush-v4")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--total-steps", type=int, default=1_000_000)
    p.add_argument("--eval-freq", type=int, default=5000)
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--exp-name", default="sb3_push")
    args = p.parse_args()

    env = gym.make(args.env, reward_type="sparse")
    eval_env = gym.make(args.env, reward_type="sparse")

    model = SAC(
        "MultiInputPolicy", env,
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs=dict(n_sampled_goal=4, goal_selection_strategy="future"),
        learning_rate=1e-3, gamma=0.98, tau=0.05, batch_size=256,
        policy_kwargs=dict(net_arch=[256, 256, 256]),
        seed=args.seed, verbose=1,
    )

    run_dir = os.path.join(args.out_dir, args.exp_name, f"seed{args.seed}")
    os.makedirs(run_dir, exist_ok=True)
    cb = CsvEvalCallback(eval_env, os.path.join(run_dir, "progress.csv"), args.eval_freq)
    model.learn(total_timesteps=args.total_steps, callback=cb)
    model.save(os.path.join(run_dir, "model"))
    env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
