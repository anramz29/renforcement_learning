"""All hyperparameters for a SAC(+HER) run, loaded from YAML and overridable from the CLI."""
from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass, field, fields
from typing import Optional

import yaml


@dataclass
class Config:
    # experiment identity
    exp_name: str = "debug"
    seed: int = 0
    out_dir: str = "runs"

    # environment
    env_id: str = "FetchReach-v4"
    reward_mode: str = "sparse"  # "sparse" or "dense"
    max_episode_steps: int = 50

    # HER
    use_her: bool = True
    her_k: int = 4
    her_strategy: str = "future"  # "future" or "final"

    # schedule (follows the HER paper's single-worker setup)
    n_epochs: int = 200
    n_cycles: int = 50
    n_episodes_per_cycle: int = 2
    n_updates_per_cycle: int = 40
    n_eval_episodes: int = 10

    # replay buffer
    buffer_size_episodes: int = 10000
    batch_size: int = 256

    # SAC
    hidden_dim: int = 256
    n_hidden_layers: int = 3
    gamma: float = 0.98
    tau: float = 0.05
    actor_lr: float = 1e-3
    critic_lr: float = 1e-3
    alpha_lr: float = 1e-3
    auto_alpha: bool = True
    init_alpha: float = 0.05
    target_entropy: Optional[float] = None  # defaults to -action_dim if None
    clip_target_q: bool = True

    # normalizer
    norm_clip: float = 5.0
    norm_eps: float = 1e-2

    # misc
    torch_threads: int = 1
    device: str = "cpu"
    log_every: int = 1  # epochs between CSV rows
    save_model: bool = True

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        return cls(**data)

    def update_from_dict(self, overrides: dict) -> None:
        valid = {f.name for f in fields(self)}
        for k, v in overrides.items():
            if v is None:
                continue
            if k not in valid:
                raise ValueError(f"Unknown config field: {k}")
            setattr(self, k, v)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=True)


def _str2bool(s: str) -> bool:
    return s.lower() in ("1", "true", "yes")


def build_arg_parser() -> argparse.ArgumentParser:
    """CLI overrides for any Config field, plus --config to load a YAML base."""
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=None, help="YAML file with base config")
    hints = dataclasses.fields(Config)
    resolved = __import__("typing").get_type_hints(Config)
    for f in hints:
        flag = "--" + f.name.replace("_", "-")
        t = resolved[f.name]
        if t is bool:
            p.add_argument(flag, dest=f.name, type=_str2bool, default=None)
        elif t is Optional[float] or t == "Optional[float]":
            p.add_argument(flag, dest=f.name, type=float, default=None)
        else:
            p.add_argument(flag, dest=f.name, type=t, default=None)
    return p


def parse_config(argv: Optional[list] = None) -> Config:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cfg = Config.from_yaml(args.config) if args.config else Config()
    overrides = {k: v for k, v in vars(args).items() if k != "config"}
    cfg.update_from_dict(overrides)
    return cfg
