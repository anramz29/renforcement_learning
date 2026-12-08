"""Pop open a MuJoCo viewer window and watch the arm move -- random actions by
default, or a trained checkpoint's policy with --checkpoint.
"""
import argparse
import sys
import time

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch

gym.register_envs(gymnasium_robotics)
sys.path.insert(0, "src")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env-id", default="FetchReach-v4")
    p.add_argument("--reward-mode", default="sparse")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--fps", type=float, default=25)
    args = p.parse_args()

    env = gym.make(args.env_id, reward_type=args.reward_mode, render_mode="human")

    agent = obs_norm = goal_norm = None
    if args.checkpoint:
        from sac_her.config import Config
        from sac_her.envs import space_dims
        from sac_her.normalizer import Normalizer
        from sac_her.sac import SACAgent

        dims = space_dims(env)
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        agent = SACAgent(dims["obs_dim"] + dims["goal_dim"], dims["action_dim"], Config())
        agent.load_state_dict(ckpt["agent"])
        obs_norm = Normalizer(dims["obs_dim"])
        obs_norm.load_state_dict(ckpt["obs_norm"])
        goal_norm = Normalizer(dims["goal_dim"])
        goal_norm.load_state_dict(ckpt["goal_norm"])
        print(f"Loaded trained policy from {args.checkpoint}")
    else:
        print("No --checkpoint given: showing random actions.")

    for ep in range(args.episodes):
        obs_dict, _ = env.reset()
        g = obs_dict["desired_goal"]
        for _ in range(50):
            if agent is not None:
                state = np.concatenate([
                    obs_norm.normalize(obs_dict["observation"]),
                    goal_norm.normalize(g),
                ]).astype(np.float32)
                action = agent.act(state, deterministic=True)
            else:
                action = env.action_space.sample()
            obs_dict, _, _, _, info = env.step(action)
            env.render()
            time.sleep(1.0 / args.fps)
        print(f"episode {ep}: success={info.get('is_success')}")
    env.close()


if __name__ == "__main__":
    main()
