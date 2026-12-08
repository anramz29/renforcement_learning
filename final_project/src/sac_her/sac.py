"""Goal-conditioned SAC: tanh-squashed Gaussian actor, twin Q critics, automatic
entropy coefficient tuning. The "goal-conditioning" is just concatenating the
(normalized) observation and goal and treating it as the state.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0


def mlp(in_dim: int, out_dim: int, hidden_dim: int, n_hidden_layers: int) -> nn.Sequential:
    layers = [nn.Linear(in_dim, hidden_dim), nn.ReLU()]
    for _ in range(n_hidden_layers - 1):
        layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
    layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int, n_hidden_layers: int):
        super().__init__()
        self.net = mlp(state_dim, 2 * action_dim, hidden_dim, n_hidden_layers)
        self.action_dim = action_dim

    def forward(self, state: torch.Tensor):
        out = self.net(state)
        mean, log_std = out.chunk(2, dim=-1)
        log_std = torch.clamp(log_std, LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    def sample(self, state: torch.Tensor):
        mean, log_std = self.forward(state)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        x = normal.rsample()
        action = torch.tanh(x)
        # tanh-squash log-prob correction (SAC paper, appendix C)
        log_prob = normal.log_prob(x) - torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(-1, keepdim=True)
        return action, log_prob, torch.tanh(mean)


class Critic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int, n_hidden_layers: int):
        super().__init__()
        self.q1 = mlp(state_dim + action_dim, 1, hidden_dim, n_hidden_layers)
        self.q2 = mlp(state_dim + action_dim, 1, hidden_dim, n_hidden_layers)

    def forward(self, state: torch.Tensor, action: torch.Tensor):
        sa = torch.cat([state, action], dim=-1)
        return self.q1(sa), self.q2(sa)


class SACAgent:
    def __init__(self, state_dim: int, action_dim: int, cfg, device: str = "cpu"):
        self.device = torch.device(device)
        self.gamma = cfg.gamma
        self.tau = cfg.tau
        self.clip_target_q = cfg.clip_target_q
        self.q_min = -1.0 / (1.0 - cfg.gamma)
        self.q_max = 0.0
        self.action_dim = action_dim

        self.actor = Actor(state_dim, action_dim, cfg.hidden_dim, cfg.n_hidden_layers).to(self.device)
        self.critic = Critic(state_dim, action_dim, cfg.hidden_dim, cfg.n_hidden_layers).to(self.device)
        self.critic_target = Critic(state_dim, action_dim, cfg.hidden_dim, cfg.n_hidden_layers).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        for p in self.critic_target.parameters():
            p.requires_grad_(False)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)

        self.auto_alpha = cfg.auto_alpha
        if self.auto_alpha:
            self.target_entropy = cfg.target_entropy if cfg.target_entropy is not None else -float(action_dim)
            self.log_alpha = torch.tensor(np.log(cfg.init_alpha), requires_grad=True, device=self.device)
            self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg.alpha_lr)
        else:
            self.log_alpha = torch.tensor(np.log(cfg.init_alpha), device=self.device)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    @torch.no_grad()
    def act(self, state: np.ndarray, deterministic: bool = False) -> np.ndarray:
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        action, _, mean_action = self.actor.sample(state_t)
        out = mean_action if deterministic else action
        return out.squeeze(0).cpu().numpy()

    def update(self, batch: dict) -> dict:
        state = torch.as_tensor(batch["state"], dtype=torch.float32, device=self.device)
        action = torch.as_tensor(batch["action"], dtype=torch.float32, device=self.device)
        reward = torch.as_tensor(batch["reward"], dtype=torch.float32, device=self.device)
        next_state = torch.as_tensor(batch["next_state"], dtype=torch.float32, device=self.device)

        # --- critic update ---
        with torch.no_grad():
            next_action, next_log_prob, _ = self.actor.sample(next_state)
            tq1, tq2 = self.critic_target(next_state, next_action)
            target_q = torch.min(tq1, tq2) - self.alpha * next_log_prob
            target = reward + self.gamma * target_q  # no terminal masking: episodes end only at the time limit
            if self.clip_target_q:
                target = torch.clamp(target, self.q_min, self.q_max)

        q1, q2 = self.critic(state, action)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        # --- actor update ---
        new_action, log_prob, _ = self.actor.sample(state)
        q1_new, q2_new = self.critic(state, new_action)
        q_new = torch.min(q1_new, q2_new)
        actor_loss = (self.alpha.detach() * log_prob - q_new).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        # --- entropy coefficient update ---
        if self.auto_alpha:
            alpha_loss = -(self.log_alpha * (log_prob.detach() + self.target_entropy)).mean()
            self.alpha_opt.zero_grad()
            alpha_loss.backward()
            self.alpha_opt.step()
        else:
            alpha_loss = torch.tensor(0.0)

        # --- soft target update ---
        with torch.no_grad():
            for p, tp in zip(self.critic.parameters(), self.critic_target.parameters()):
                tp.mul_(1 - self.tau).add_(self.tau * p)

        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
            "alpha_loss": alpha_loss.item(),
            "alpha": self.alpha.item(),
            "mean_q": q_new.mean().item(),
            "entropy": (-log_prob).mean().item(),
        }

    def state_dict(self) -> dict:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
        }

    def load_state_dict(self, d: dict) -> None:
        self.actor.load_state_dict(d["actor"])
        self.critic.load_state_dict(d["critic"])
        self.critic_target.load_state_dict(d["critic_target"])
        with torch.no_grad():
            self.log_alpha.copy_(d["log_alpha"])
