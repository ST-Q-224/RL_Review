"""
PPO Agent — Proximal Policy Optimization for continuous-action spaces.

Implements
----------
* Rollout buffer with GAE-λ advantage estimation
* Clipped surrogate objective
* Value-function loss with optional clipping
* Entropy bonus
* Global gradient norm clipping
* Linear learning-rate annealing

Reference: Schulman et al., "Proximal Policy Optimization Algorithms" (2017)
           https://arxiv.org/abs/1707.06347
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from networks import ActorCritic


# ──────────────────────────────────────────────────────────────
# Config dataclass
# ──────────────────────────────────────────────────────────────

@dataclass
class PPOConfig:
    # Rollout
    n_steps: int = 2048
    num_envs: int = 8
    total_timesteps: int = 10_000_000

    # Update
    n_epochs: int = 10
    batch_size: int = 256
    learning_rate: float = 3e-4
    lr_anneal: bool = True

    # Clipping
    clip_coef: float = 0.2
    clip_vloss: bool = True
    max_grad_norm: float = 0.5

    # Loss weights
    vf_coef: float = 0.5
    ent_coef: float = 0.01

    # GAE
    gamma: float = 0.99
    gae_lambda: float = 0.95

    # Network
    hidden_sizes: List[int] = field(default_factory=lambda: [256, 256])
    activation: str = "tanh"
    log_std_init: float = 0.0
    ortho_init: bool = True

    @classmethod
    def from_dict(cls, d: dict) -> "PPOConfig":
        ppo_d = {**d.get("ppo", {}), **d.get("network", {})}
        ppo_d["num_envs"] = d.get("env", {}).get("num_envs", cls.num_envs)
        valid = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in ppo_d.items() if k in valid})


# ──────────────────────────────────────────────────────────────
# Rollout Buffer
# ──────────────────────────────────────────────────────────────

class RolloutBuffer:
    """Stores a single rollout from *num_envs* parallel environments."""

    def __init__(self, n_steps: int, num_envs: int, obs_dim: int, act_dim: int, device: torch.device):
        self.n_steps = n_steps
        self.num_envs = num_envs
        self.device = device
        shape_sa = (n_steps, num_envs)

        self.obs      = torch.zeros((*shape_sa, obs_dim), device=device)
        self.actions  = torch.zeros((*shape_sa, act_dim), device=device)
        self.log_probs= torch.zeros(shape_sa, device=device)
        self.rewards  = torch.zeros(shape_sa, device=device)
        self.dones    = torch.zeros(shape_sa, device=device)
        self.values   = torch.zeros(shape_sa, device=device)
        # Computed after rollout
        self.advantages = torch.zeros(shape_sa, device=device)
        self.returns    = torch.zeros(shape_sa, device=device)
        self._ptr = 0

    def add(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        log_prob: torch.Tensor,
        reward: torch.Tensor,
        done: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        self.obs[self._ptr]       = obs
        self.actions[self._ptr]   = action
        self.log_probs[self._ptr] = log_prob
        self.rewards[self._ptr]   = reward
        self.dones[self._ptr]     = done
        self.values[self._ptr]    = value
        self._ptr += 1

    def compute_gae(self, last_value: torch.Tensor, last_done: torch.Tensor, gamma: float, gae_lambda: float) -> None:
        """Compute GAE advantages and discounted returns in-place."""
        gae = torch.zeros(self.num_envs, device=self.device)
        for t in reversed(range(self.n_steps)):
            next_val  = last_value if t == self.n_steps - 1 else self.values[t + 1]
            next_done = last_done  if t == self.n_steps - 1 else self.dones[t + 1]
            delta = self.rewards[t] + gamma * next_val * (1.0 - next_done) - self.values[t]
            gae   = delta + gamma * gae_lambda * (1.0 - next_done) * gae
            self.advantages[t] = gae
        self.returns = self.advantages + self.values
        self._ptr = 0  # reset pointer

    def get_minibatches(self, batch_size: int) -> List[Dict[str, torch.Tensor]]:
        """Flatten the rollout and yield shuffled mini-batches."""
        N = self.n_steps * self.num_envs
        idx = torch.randperm(N, device=self.device)

        obs_flat       = self.obs.view(N, -1)
        act_flat       = self.actions.view(N, -1)
        lp_flat        = self.log_probs.view(N)
        adv_flat       = self.advantages.view(N)
        ret_flat       = self.returns.view(N)
        val_flat       = self.values.view(N)

        # Normalise advantages per mini-batch (common practice)
        adv_flat = (adv_flat - adv_flat.mean()) / (adv_flat.std() + 1e-8)

        batches = []
        for start in range(0, N, batch_size):
            mb_idx = idx[start : start + batch_size]
            batches.append({
                "obs":       obs_flat[mb_idx],
                "actions":   act_flat[mb_idx],
                "log_probs": lp_flat[mb_idx],
                "advantages":adv_flat[mb_idx],
                "returns":   ret_flat[mb_idx],
                "values":    val_flat[mb_idx],
            })
        return batches


# ──────────────────────────────────────────────────────────────
# PPO Agent
# ──────────────────────────────────────────────────────────────

class PPOAgent:
    """
    Manages the ActorCritic network, RolloutBuffer, and PPO update step.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        cfg: PPOConfig,
        device: torch.device,
    ) -> None:
        self.cfg    = cfg
        self.device = device

        self.ac = ActorCritic(
            obs_dim       = obs_dim,
            act_dim       = act_dim,
            hidden_sizes  = cfg.hidden_sizes,
            activation    = cfg.activation,
            log_std_init  = cfg.log_std_init,
            ortho_init    = cfg.ortho_init,
        ).to(device)

        self.optimizer = optim.Adam(self.ac.parameters(), lr=cfg.learning_rate, eps=1e-5)

        self.buffer = RolloutBuffer(
            n_steps  = cfg.n_steps,
            num_envs = cfg.num_envs,
            obs_dim  = obs_dim,
            act_dim  = act_dim,
            device   = device,
        )

        # Total number of PPO update calls (for lr annealing)
        self.total_updates = (cfg.total_timesteps // (cfg.n_steps * cfg.num_envs))

    # ── Inference ──────────────────────────────────────────────

    @torch.no_grad()
    def collect_step(self, obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Given a numpy obs (num_envs, obs_dim), sample action + log_prob + value.
        Returns numpy arrays ready to step the env.
        """
        obs_t  = torch.from_numpy(obs).float().to(self.device)
        action, log_prob, _ = self.ac.get_action(obs_t)
        value = self.ac.get_value(obs_t)
        return action.cpu().numpy(), log_prob.cpu(), value.cpu()

    # ── Update ──────────────────────────────────────────────────

    def update(self, update_idx: int) -> Dict[str, float]:
        """
        Run n_epochs passes over the stored rollout.
        Returns a dict of mean loss statistics.
        """
        cfg = self.cfg

        # Optionally anneal lr
        if cfg.lr_anneal:
            frac = 1.0 - update_idx / self.total_updates
            new_lr = frac * cfg.learning_rate
            for g in self.optimizer.param_groups:
                g["lr"] = new_lr

        stats: Dict[str, List[float]] = {
            "policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": [], "clip_frac": []
        }

        for _ in range(cfg.n_epochs):
            for mb in self.buffer.get_minibatches(cfg.batch_size):
                obs        = mb["obs"]
                actions    = mb["actions"]
                old_lp     = mb["log_probs"]
                advantages = mb["advantages"]
                returns    = mb["returns"]
                old_values = mb["values"]

                # Re-evaluate
                values, new_lp, entropy = self.ac.evaluate_actions(obs, actions)

                log_ratio = new_lp - old_lp
                ratio     = log_ratio.exp()

                # PPO clipped surrogate
                pg_loss1 = -advantages * ratio
                pg_loss2 = -advantages * ratio.clamp(1 - cfg.clip_coef, 1 + cfg.clip_coef)
                pg_loss  = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                if cfg.clip_vloss:
                    v_clipped = old_values + (values - old_values).clamp(-cfg.clip_coef, cfg.clip_coef)
                    vf_loss   = torch.max(
                        nn.functional.mse_loss(values, returns),
                        nn.functional.mse_loss(v_clipped, returns),
                    )
                else:
                    vf_loss = nn.functional.mse_loss(values, returns)

                entropy_loss = -entropy.mean()

                loss = pg_loss + cfg.vf_coef * vf_loss + cfg.ent_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.ac.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                # Diagnostics
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean().item()
                    clip_frac = ((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item()

                stats["policy_loss"].append(pg_loss.item())
                stats["value_loss"].append(vf_loss.item())
                stats["entropy"].append(-entropy_loss.item())
                stats["approx_kl"].append(approx_kl)
                stats["clip_frac"].append(clip_frac)

        return {k: float(np.mean(v)) for k, v in stats.items()}

    # ── Checkpointing ──────────────────────────────────────────

    def save(self, path: str) -> None:
        torch.save({
            "ac_state_dict":        self.ac.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.ac.load_state_dict(ckpt["ac_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
