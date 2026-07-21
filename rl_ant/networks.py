"""
Actor-Critic networks for PPO on continuous-action MuJoCo environments.

Architecture
------------
Both actor and critic share the same MLP backbone style but are
kept as separate networks (no shared trunk) for stability.

Actor  : outputs Gaussian mean μ(s); log_std is a learned parameter
Critic : outputs scalar V(s)
"""

import numpy as np
import torch
import torch.nn as nn
from typing import List, Tuple


# ──────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────

def _make_mlp(
    in_dim: int,
    hidden_sizes: List[int],
    activation: nn.Module,
    ortho_init: bool,
    gain: float = np.sqrt(2),
) -> nn.Sequential:
    """Build a fully-connected MLP with optional orthogonal init."""
    layers = []
    prev = in_dim
    for h in hidden_sizes:
        linear = nn.Linear(prev, h)
        if ortho_init:
            nn.init.orthogonal_(linear.weight, gain=gain)
            nn.init.zeros_(linear.bias)
        layers += [linear, activation]
        prev = h
    return nn.Sequential(*layers)


# ──────────────────────────────────────────────────────────────
# Actor  (Gaussian policy)
# ──────────────────────────────────────────────────────────────

class Actor(nn.Module):
    """
    Stochastic Gaussian actor.

    Forward pass returns the distribution mean μ(s).
    log_std is a standalone learned parameter (not state-dependent).
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_sizes: List[int],
        activation: str = "tanh",
        log_std_init: float = 0.0,
        ortho_init: bool = True,
    ) -> None:
        super().__init__()
        act_fn = nn.Tanh() if activation == "tanh" else nn.ReLU()

        self.net = _make_mlp(obs_dim, hidden_sizes, act_fn, ortho_init, gain=np.sqrt(2))

        # Output head — small gain for a near-zero initial policy
        self.mean_head = nn.Linear(hidden_sizes[-1], act_dim)
        if ortho_init:
            nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
            nn.init.zeros_(self.mean_head.bias)

        # log_std: shared across all state dims, independent of s
        self.log_std = nn.Parameter(torch.full((act_dim,), log_std_init))

    def forward(self, obs: torch.Tensor) -> torch.distributions.Normal:
        """Return a Normal distribution given an observation batch."""
        mean = self.mean_head(self.net(obs))
        std = self.log_std.exp().expand_as(mean)
        return torch.distributions.Normal(mean, std)

    def get_action(
        self, obs: torch.Tensor, deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample an action.

        Returns
        -------
        action       : sampled (or mean) action
        log_prob     : sum of log-probs across action dimensions
        entropy      : mean entropy of the distribution
        """
        dist = self(obs)
        if deterministic:
            action = dist.mean
        else:
            action = dist.rsample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return action, log_prob, entropy


# ──────────────────────────────────────────────────────────────
# Critic  (state value function)
# ──────────────────────────────────────────────────────────────

class Critic(nn.Module):
    """
    Scalar value function V(s).
    """

    def __init__(
        self,
        obs_dim: int,
        hidden_sizes: List[int],
        activation: str = "tanh",
        ortho_init: bool = True,
    ) -> None:
        super().__init__()
        act_fn = nn.Tanh() if activation == "tanh" else nn.ReLU()

        self.net = _make_mlp(obs_dim, hidden_sizes, act_fn, ortho_init, gain=np.sqrt(2))

        self.value_head = nn.Linear(hidden_sizes[-1], 1)
        if ortho_init:
            nn.init.orthogonal_(self.value_head.weight, gain=1.0)
            nn.init.zeros_(self.value_head.bias)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Return V(s) with shape (batch,)."""
        return self.value_head(self.net(obs)).squeeze(-1)


# ──────────────────────────────────────────────────────────────
# ActorCritic  (convenience wrapper)
# ──────────────────────────────────────────────────────────────

class ActorCritic(nn.Module):
    """
    Wraps Actor and Critic into a single nn.Module for easy
    parameter grouping and checkpoint saving.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_sizes: List[int],
        activation: str = "tanh",
        log_std_init: float = 0.0,
        ortho_init: bool = True,
    ) -> None:
        super().__init__()
        self.actor = Actor(
            obs_dim, act_dim, hidden_sizes, activation, log_std_init, ortho_init
        )
        self.critic = Critic(obs_dim, hidden_sizes, activation, ortho_init)

    # ── convenience delegation ──
    def get_action(self, obs: torch.Tensor, deterministic: bool = False):
        return self.actor.get_action(obs, deterministic)

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs)

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Used during the PPO update to re-evaluate stored (obs, action) pairs.

        Returns
        -------
        values   : V(s)
        log_prob : log π(a|s)
        entropy  : H[π(·|s)]
        """
        dist = self.actor(obs)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        values = self.critic(obs)
        return values, log_prob, entropy
